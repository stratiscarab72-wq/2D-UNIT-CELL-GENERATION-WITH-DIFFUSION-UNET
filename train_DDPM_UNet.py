"""
Conditional DDPM training on the 64x64 RVE dataset — UNet variant.
==================================================================
STANDALONE: does not import from any other training script.

Architecture: an improved-DDPM-style UNet (encoder / bottleneck / decoder with
skip connections), conditioned on a target homogenized stiffness C_hom.

  - Resolutions: 64 -> 32 -> 16 -> 8 -> 16 -> 32 -> 64  (CH_MULT controls width)
  - Self-attention at the 16x16 and 8x8 levels only (ATTN_RESOLUTIONS): cheap
    (256 / 64 tokens) versus the flat backbone's 4096 tokens.
  - ResBlock with Adaptive GroupNorm modulation: (1 + scale(c)) * GN(h) + shift(c)
  - Zero-initialized final conv inside each ResBlock / the head -> identity at init
  - Residual skips with 1x1 projection when channels change

Conditioning (same as the ResBlock variant):
  - timestep t  -> sinusoidal embedding -> time MLP -> t_feat (128)
  - C_hom c     -> c_mlp                              -> c_feat (32)
  - cond_feat = cat([t_feat, c_feat]) -> 160-d, fed into every ResBlock
  - Classifier-free guidance: c is zeroed out with probability P_UNCOND

Outputs (results_UNet/):
    results_UNet/weights/eps_net_UNet_final.pth
    results_UNet/weights/eps_net_UNet_epoch_{N}.pth
    results_UNet/weights/c_hom_stats.npz
    results_UNet/losses/train_val_losses_UNet.npz
    results_UNet/losses/loss_curve_UNet.png

Run:
    python train_DDPM_UNet.py
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # avoid OpenMP libiomp5md.dll clash (conda MKL + pip torch)
import math
import time
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt


# =============================================================================
# 1. Hyperparameters  (all tunable here)
# =============================================================================

# ---- Data ----
# DATA_PATH is the "primary" dataset: it is what's used in single-dataset mode
# (MIX_DATASETS = False) and what the sampler reads to pull "real" targets.
DATA_PATH   = os.path.join("data_upsampled", "rve_dataset_upsampled_64.npz")
IMG_SIZE    = 64
IMG_DIM     = IMG_SIZE * IMG_SIZE      # only used when flattening for stats

N_USE       = 25000   # TOTAL number of samples to consume (across all datasets when mixing).
TRAIN_SPLIT = 0.8     # fraction of N_USE used for training; the rest is validation

# ---- Dataset mixing ----
# Blend two (or more) .npz datasets into one training set.
#   - MIX_DATASETS = False -> single-dataset mode: train on DATA_PATH only,
#     taking the first N_USE samples (original behaviour). Nothing else matters.
#   - MIX_DATASETS = True  -> mix the files listed in DATASETS below. Each entry
#     is (path, weight); weights are each file's SHARE of the final set and are
#     normalized internally, so (3, 1), (0.75, 0.25) and (75, 25) are equivalent.
#     Per-file counts are round(share_i * N_USE) (largest shares absorb rounding
#     remainder). Samples are taken in file order from each file, the merged set
#     is then shuffled and split train/val. Mixing different schemas is fine:
#     each file contributes the same [C11, C12, C22, C33] 4-vector regardless of
#     whether it stores `properties_raw` or a 3x3 `C_hom`.
MIX_DATASETS = True
DATASETS = [
    (DATA_PATH,                                   0.8),   # 80% 2D Orthotripic
    (os.path.join("data", "rve_dataset_crystal.npz"),     0.2),   # 20% crystal
]

# ---- C_hom conditioning ----
# Condition on the 4 independent stiffness components [C11, C12, C22, C33].
# (The downloaded dataset drops the near-zero shear-coupling terms C13, C23.)
C_RAW_DIM  = 4
C_FEAT_DIM = 32
P_UNCOND   = 0.10

# ---- Diffusion schedule ----
TIMESTEPS  = 1000
BETA_START = 1e-4
BETA_END   = 0.02

# ---- Architecture (UNet) ----
# Sized for ~3-5M params and to fit BATCH_SIZE=256 in 12 GB. Training VRAM is
# dominated by activation memory (batch x resolution x channels x #blocks), NOT
# by param count, so the levers that matter are BASE_CH (high-res channel width)
# and N_RES_PER_LEVEL (#blocks) -- which also happen to set the param count.
BASE_CH          = 32          # channel width at the finest (64x64) level -> 32,64,128,128 per level
CH_MULT          = (1, 2, 4, 4)  # per-level width multiplier: 32,64,128,128 at res 64,32,16,8
N_RES_PER_LEVEL  = 1           # ResBlocks per encoder level (decoder uses N+1, improved-DDPM style)
ATTN_RESOLUTIONS = (16, 8)     # apply self-attention at these feature-map sizes; () disables attention
ATTN_HEAD_DIM    = 64          # heads per attn block = channels // ATTN_HEAD_DIM (keeps head_dim=64,
                               # the fast/safe size for the memory-efficient SDPA kernel on this build)
GROUPS           = 8           # GroupNorm groups; must divide every channel count (32/64/128 -> ok)
DROPOUT          = 0.1
T_EMB_DIM        = 64
T_FEATURE_DIM    = 128
COND_DIM         = T_FEATURE_DIM + C_FEAT_DIM   # 128 + 32 = 160

# ---- Optimization ----
BATCH_SIZE = 256
EPOCHS     = 500
LR         = 1e-4
SEED       = 0

# ---- Output paths ----
RESULTS_DIR       = "results_UNet"
WEIGHTS_DIR       = os.path.join(RESULTS_DIR, "weights")
LOSSES_DIR        = os.path.join(RESULTS_DIR, "losses")
WEIGHTS_FINAL     = "eps_net_UNet_final.pth"
WEIGHTS_EPOCH_FMT = "eps_net_UNet_epoch_{epoch}.pth"
STATS_FILE        = "c_hom_stats.npz"
LOSS_HIST_FILE    = "train_val_losses_UNet.npz"
LOSS_PLOT_FILE    = "loss_curve_UNet.png"
CHECKPOINT_EVERY  = 50

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# GPU perf knobs: autotune conv kernels for the fixed shapes, allow TF32
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


# =============================================================================
# 2. Helpers
# =============================================================================

def zero_module(module: nn.Module) -> nn.Module:
    """Zero out all parameters of a module (used to make ResBlock branches
    output zero at init -> the block starts as identity)."""
    for p in module.parameters():
        p.detach().zero_()
    return module


def autocast_ctx():
    """BF16 autocast on CUDA (Tensor Cores); no-op on CPU."""
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                          enabled=(DEVICE.type == "cuda"))


# =============================================================================
# 3. Sinusoidal time embedding
# =============================================================================

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half  = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device) / half
        )
        args = t.float().unsqueeze(1) * freqs
        return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


# =============================================================================
# 4. ResBlock (improved-DDPM style with AdaGN)
# =============================================================================
#
# Forward:
#   h = in_layers(x)                      = Conv(SiLU(GN(x)))
#   emb = emb_layers(cond_feat) reshaped  = Linear(SiLU(cond)) -> (B, 2C, 1, 1)
#   scale, shift = chunk(emb, 2)
#   h = out_norm(h) * (1 + scale) + shift                 <- AdaGN
#   h = out_layers(h)                     = zero_init_Conv(Dropout(SiLU(h)))
#   return skip(x) + h
#
# The "(1 + scale)" and zero-init final conv mean the residual branch returns 0
# at init, so the block starts equal to skip(x). The 1x1 skip handles the
# channel changes between UNet levels (and the decoder skip-concatenations).

class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int,
                 dropout: float = DROPOUT, groups: int = GROUPS):
        super().__init__()
        self.in_layers = nn.Sequential(
            nn.GroupNorm(groups, in_ch),
            nn.SiLU(),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
        )
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 2 * out_ch),    # produces (scale, shift)
        )
        self.out_norm   = nn.GroupNorm(groups, out_ch)
        self.out_layers = nn.Sequential(
            nn.SiLU(),
            nn.Dropout(dropout),
            zero_module(nn.Conv2d(out_ch, out_ch, 3, padding=1)),
        )
        self.skip = (nn.Identity() if in_ch == out_ch
                     else nn.Conv2d(in_ch, out_ch, 1))

    def forward(self, x: torch.Tensor, cond_feat: torch.Tensor) -> torch.Tensor:
        # x         : (B, in_ch,  H, W)
        # cond_feat : (B, cond_dim)
        h    = self.in_layers(x)                                # (B, out_ch, H, W)
        emb  = self.emb_layers(cond_feat)[:, :, None, None]     # (B, 2*out_ch, 1, 1)
        scale, shift = emb.chunk(2, dim=1)                      # each (B, out_ch, 1, 1)
        h    = self.out_norm(h) * (1.0 + scale) + shift          # AdaGN
        h    = self.out_layers(h)
        return self.skip(x) + h


# =============================================================================
# 4b. AttentionBlock (improved-DDPM style spatial self-attention)
# =============================================================================

class AttentionBlock(nn.Module):
    """Spatial self-attention over a feature map. Zero-init output projection ->
    starts as identity, like the ResBlocks. In the UNet this only runs at the
    16x16 and 8x8 levels, so the token count (256 / 64) is small and cheap."""
    def __init__(self, channels: int, num_heads: int = 1, groups: int = GROUPS):
        super().__init__()
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        self.num_heads = num_heads
        self.norm      = nn.GroupNorm(groups, channels)
        self.qkv       = nn.Conv1d(channels, channels * 3, 1)
        self.proj_out  = zero_module(nn.Conv1d(channels, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B, C, H, W)
        b, c, h, w = x.shape
        xf  = x.reshape(b, c, h * w)                       # (B, C, T)
        qkv = self.qkv(self.norm(xf))                      # (B, 3C, T)
        ch  = c // self.num_heads
        qkv = qkv.reshape(b, self.num_heads, 3 * ch, h * w)
        q, k, v = qkv.chunk(3, dim=2)                      # each (B, H, ch, T)
        # .contiguous() keeps the memory-efficient SDPA kernel usable. On this
        # build (Win + Blackwell + torch cu128) flash attention isn't compiled
        # and cuDNN attention is disabled, so the only fused kernel is the
        # memory-efficient one -- and it rejects the non-contiguous
        # chunk()+transpose() views, silently falling back to the math backend
        # (which materializes a full TxT attention matrix). Harmless-but-cheap
        # here; it was catastrophic on the flat 64x64 net (T=4096 -> ~64 GiB).
        q = q.transpose(-2, -1).contiguous()               # (B, H, T, ch)
        k = k.transpose(-2, -1).contiguous()
        v = v.transpose(-2, -1).contiguous()
        out = F.scaled_dot_product_attention(q, k, v)      # (B, H, T, ch)
        out = out.transpose(-2, -1).reshape(b, c, h * w)   # (B, C, T)
        out = self.proj_out(out)
        return (xf + out).reshape(b, c, h, w)


# =============================================================================
# 4c. Down / Up sampling (plain conv, no conditioning)
# =============================================================================

class Downsample(nn.Module):
    """Halve H,W with a stride-2 3x3 conv (channels unchanged)."""
    def __init__(self, channels: int):
        super().__init__()
        self.op = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class Upsample(nn.Module):
    """Double H,W with nearest interpolation then a 3x3 conv (channels unchanged)."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


# =============================================================================
# 5. EpsNet — UNet noise predictor
# =============================================================================
#
# Pipeline:
#   x_t (B, 64, 64) -> unsqueeze -> (B, 1, 64, 64)
#   stem: Conv2d(1, BASE_CH, 3)
#
#   t -> SinusoidalEmb -> time_mlp -> t_feat (B, 128)
#   c -> c_mlp                     -> c_feat (B,  32)
#   cond_feat = cat([t_feat, c_feat]) (B, 160), fed to every ResBlock
#
#   encoder: per level, N_RES_PER_LEVEL ResBlocks (+attn at ATTN_RESOLUTIONS),
#            then a Downsample; every block output pushed onto the skip stack.
#   middle : ResBlock -> Attention -> ResBlock at 8x8.
#   decoder: per level, (N_RES_PER_LEVEL+1) ResBlocks each preceded by a
#            skip-concat (+attn at ATTN_RESOLUTIONS), then an Upsample.
#
#   head: GN -> SiLU -> zero_init_Conv2d(BASE_CH, 1, 3) -> (B, 1, 64, 64)
#   squeeze channel -> (B, 64, 64)

class EpsNet(nn.Module):
    def __init__(self,
                 img_size: int = IMG_SIZE,
                 base_ch: int = BASE_CH,
                 ch_mult=CH_MULT,
                 n_res_per_level: int = N_RES_PER_LEVEL,
                 attn_resolutions=ATTN_RESOLUTIONS,
                 attn_head_dim: int = ATTN_HEAD_DIM,
                 t_emb_dim: int = T_EMB_DIM,
                 t_feat_dim: int = T_FEATURE_DIM,
                 c_raw_dim: int = C_RAW_DIM,
                 c_feat_dim: int = C_FEAT_DIM,
                 groups: int = GROUPS,
                 dropout: float = DROPOUT):
        super().__init__()
        self.img_size = img_size
        cond_dim = t_feat_dim + c_feat_dim
        attn_resolutions = set(attn_resolutions)

        # Time pathway
        self.time_emb = SinusoidalTimeEmbedding(t_emb_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(t_emb_dim, t_feat_dim), nn.SiLU(),
            nn.Linear(t_feat_dim, t_feat_dim),
        )
        # Condition pathway
        self.c_mlp = nn.Sequential(
            nn.Linear(c_raw_dim, c_feat_dim), nn.SiLU(),
            nn.Linear(c_feat_dim, c_feat_dim),
        )

        def make_attn(channels):
            return AttentionBlock(channels,
                                  num_heads=max(1, channels // attn_head_dim),
                                  groups=groups)

        def res_block(in_ch, out_ch):
            return ResBlock(in_ch, out_ch, cond_dim, dropout=dropout, groups=groups)

        n_levels = len(ch_mult)

        # ---- Encoder ----
        # Each entry of down_blocks is a small ModuleList run in order. We also
        # record the output-channel count of every entry so the decoder knows
        # the skip width to concatenate (improved-DDPM "hs" stack).
        self.stem = nn.Conv2d(1, base_ch, 3, padding=1)
        self.down_blocks = nn.ModuleList()
        skip_chs = [base_ch]            # stem output is the first skip
        ch  = base_ch
        res = img_size
        for level, mult in enumerate(ch_mult):
            out_ch = base_ch * mult
            for _ in range(n_res_per_level):
                blocks = [res_block(ch, out_ch)]
                ch = out_ch
                if res in attn_resolutions:
                    blocks.append(make_attn(ch))
                self.down_blocks.append(nn.ModuleList(blocks))
                skip_chs.append(ch)
            if level != n_levels - 1:
                self.down_blocks.append(nn.ModuleList([Downsample(ch)]))
                skip_chs.append(ch)
                res //= 2

        # ---- Middle (bottleneck) ----
        self.mid_block1 = res_block(ch, ch)
        self.mid_attn   = make_attn(ch)
        self.mid_block2 = res_block(ch, ch)

        # ---- Decoder ----
        self.up_blocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(ch_mult))):
            out_ch = base_ch * mult
            for i in range(n_res_per_level + 1):
                skip = skip_chs.pop()
                blocks = [res_block(ch + skip, out_ch)]
                ch = out_ch
                if res in attn_resolutions:
                    blocks.append(make_attn(ch))
                if level != 0 and i == n_res_per_level:
                    blocks.append(Upsample(ch))
                    res *= 2
                self.up_blocks.append(nn.ModuleList(blocks))

        # ---- Head ----
        self.out_norm = nn.GroupNorm(groups, ch)
        self.out_act  = nn.SiLU()
        # zero-init the very last conv so the model predicts ~zero noise at init
        self.out_proj = zero_module(nn.Conv2d(ch, 1, 3, padding=1))

    @staticmethod
    def _run(blocks, h, cond_feat):
        # ResBlocks are conditioned on cond_feat; Attention/Down/Up are not.
        for blk in blocks:
            h = blk(h, cond_feat) if isinstance(blk, ResBlock) else blk(h)
        return h

    def forward(self, x_t: torch.Tensor, t: torch.Tensor,
                c_norm: torch.Tensor) -> torch.Tensor:
        """
        x_t    : (B, 64, 64)
        t      : (B,)
        c_norm : (B, 4)
        returns predicted noise (B, 64, 64)
        """
        h = x_t.unsqueeze(1)                                  # (B, 1, 64, 64)

        t_feat    = self.time_mlp(self.time_emb(t))           # (B, 128)
        c_feat    = self.c_mlp(c_norm)                        # (B,  32)
        cond_feat = torch.cat([t_feat, c_feat], dim=-1)       # (B, 160)

        # Encoder (collect skips)
        h  = self.stem(h)
        hs = [h]
        for blocks in self.down_blocks:
            h = self._run(blocks, h, cond_feat)
            hs.append(h)

        # Middle
        h = self.mid_block1(h, cond_feat)
        h = self.mid_attn(h)
        h = self.mid_block2(h, cond_feat)

        # Decoder (concatenate skips)
        for blocks in self.up_blocks:
            h = torch.cat([h, hs.pop()], dim=1)
            h = self._run(blocks, h, cond_feat)

        h = self.out_proj(self.out_act(self.out_norm(h)))     # (B, 1, 64, 64)
        return h.squeeze(1)                                    # (B, 64, 64)


# =============================================================================
# 6. DDPM schedule helpers
# =============================================================================

def make_diffusion_schedule(timesteps: int = TIMESTEPS,
                            beta_start: float = BETA_START,
                            beta_end: float = BETA_END,
                            device=DEVICE):
    betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return {
        "betas":      betas,
        "alphas":     alphas,
        "alphas_cumprod": alphas_cumprod,
        "sqrt_acp":   torch.sqrt(alphas_cumprod),
        "sqrt_omacp": torch.sqrt(1.0 - alphas_cumprod),
    }


def q_sample(x0, t, sched, noise=None):
    if noise is None:
        noise = torch.randn_like(x0)
    sa  = sched["sqrt_acp"][t][:, None, None]
    som = sched["sqrt_omacp"][t][:, None, None]
    return sa * x0 + som * noise, noise


# =============================================================================
# 7. Data loading
# =============================================================================

def c_hom_to_vec(c_hom_batch: torch.Tensor) -> torch.Tensor:
    """(N,3,3) -> (N,6) upper triangle: C_11,C_12,C_22,C_13,C_23,C_33"""
    return c_hom_batch[:, [0, 0, 1, 0, 1, 2], [0, 1, 1, 2, 2, 2]]


def _read_rho_c(path: str):
    """Load one .npz -> (rho mapped to [-1,1], c_raw 4-vec [C11,C12,C22,C33]).

    Two dataset schemas are supported; both yield the same 4-vector:
      - downloaded:     properties_raw = [C11, C12, C22, C33, volume_fraction]
      - home-generated: full 3x3 C_hom tensor (pull the 4 components by index)
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset {path} not found. Run a generate_dataset*.py first.")
    d = np.load(path)
    rho = torch.from_numpy(d["rho"]).float() * 2.0 - 1.0
    if "properties_raw" in d:
        c_raw = torch.from_numpy(d["properties_raw"][:, :4]).float()
    else:
        C = torch.from_numpy(d["C_hom"]).float()
        c_raw = C[:, [0, 0, 1, 2], [0, 1, 1, 2]]
    return rho, c_raw


def _mix_counts(weights, n_use: int):
    """Split n_use samples across sources by (normalized) weight, returning
    integer per-source counts that sum exactly to n_use. The rounding remainder
    is handed to the largest-weight sources first."""
    w = np.asarray(weights, dtype=float)
    if (w <= 0).any():
        raise ValueError(f"Dataset mixing weights must be positive, got {list(weights)}.")
    fracs  = w / w.sum()
    counts = np.floor(fracs * n_use).astype(int)
    for i in np.argsort(-fracs)[: n_use - int(counts.sum())]:
        counts[i] += 1
    return counts


def load_dataset(seed: int = SEED, n_use: int = N_USE,
                 train_split: float = TRAIN_SPLIT,
                 mix: bool = MIX_DATASETS, datasets=DATASETS,
                 path: str = DATA_PATH):
    if n_use < 10:
        raise ValueError(f"N_USE = {n_use} is too small to train meaningfully.")

    # Single-dataset mode is just a one-entry mix of DATA_PATH at full weight.
    sources = list(datasets) if mix else [(path, 1.0)]
    counts  = _mix_counts([w for _, w in sources], n_use)

    if mix:
        print(f"  Mixing {len(sources)} datasets into {n_use} samples:")

    # Take the FIRST count_i samples from each file in file order (deterministic;
    # the generators already produced them in random (vf, length_scale) order),
    # then concatenate.
    rho_parts, c_parts = [], []
    for (p, w), n_i in zip(sources, counts):
        rho_i, c_i = _read_rho_c(p)
        avail = rho_i.shape[0]
        if n_i > avail:
            raise ValueError(
                f"Need {n_i} samples from {p} but it only has {avail}. "
                f"Lower N_USE or this dataset's mix weight.")
        rho_parts.append(rho_i[:n_i])
        c_parts.append(c_i[:n_i])
        if mix:
            print(f"    {p}: {n_i} / {avail} samples ({n_i / n_use:.0%})")
    rho   = torch.cat(rho_parts, dim=0)
    c_raw = torch.cat(c_parts, dim=0)

    # Shuffle the merged set, then split train / val.
    N       = rho.shape[0]
    perm    = torch.randperm(N, generator=torch.Generator().manual_seed(seed))
    n_train = int(train_split * N)
    tr_idx, val_idx = perm[:n_train], perm[n_train:]

    src_desc = "mixed datasets" if mix else os.path.basename(path)
    print(f"  Dataset ({src_desc}): using {N} samples  "
          f"(train {len(tr_idx)} / val {len(val_idx)}, split={train_split:.2f})")

    c_mean = c_raw[tr_idx].mean(0)
    c_std  = c_raw[tr_idx].std(0)
    c_norm = (c_raw - c_mean) / c_std

    # The whole dataset fits in VRAM, so park it there once and slice batches
    # directly on the GPU (no per-batch host->device copies, no DataLoader).
    return (rho[tr_idx].to(DEVICE),  c_norm[tr_idx].to(DEVICE),
            rho[val_idx].to(DEVICE), c_norm[val_idx].to(DEVICE),
            c_mean, c_std)


# =============================================================================
# 8. Training loop
# =============================================================================

def train():
    print(f"Using device: {DEVICE}")
    torch.manual_seed(SEED); np.random.seed(SEED)

    x_train, c_train, x_val, c_val, c_mean, c_std = load_dataset()
    n_train = x_train.shape[0]
    print(f"Train size: {n_train}, Validation size: {x_val.shape[0]}")

    model     = EpsNet().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    sched     = make_diffusion_schedule()

    print(f"EpsNet (UNet conditional) parameters: "
          f"{sum(p.numel() for p in model.parameters()):,}")

    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    os.makedirs(LOSSES_DIR,  exist_ok=True)
    np.savez(os.path.join(WEIGHTS_DIR, STATS_FILE),
             c_mean=c_mean.numpy(), c_std=c_std.numpy())

    train_loss_history, val_loss_history = [], []
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        # ----- TRAIN -----
        model.train()
        epoch_train_loss, n_batches = 0.0, 0
        perm = torch.randperm(n_train, device=DEVICE)
        for start in range(0, n_train, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            x0, c = x_train[idx], c_train[idx]
            B = x0.shape[0]
            mask = torch.rand(B, device=DEVICE) < P_UNCOND
            c_in = c.clone(); c_in[mask] = 0.0

            t = torch.randint(0, TIMESTEPS, (B,), device=DEVICE)
            x_t, noise = q_sample(x0, t, sched)
            with autocast_ctx():
                loss = criterion(model(x_t, t, c_in), noise)

            optimizer.zero_grad();
            loss.backward();
            optimizer.step()
            epoch_train_loss += loss.item(); n_batches += 1
        epoch_train_loss /= n_batches
        train_loss_history.append(epoch_train_loss)

        # ----- VALIDATION ----- (batched; a single 10k-sample forward spills
        # past 12 GB VRAM into shared system RAM and stalls the GPU)
        model.eval()
        n_val = x_val.shape[0]
        val_gen = torch.Generator(device=DEVICE).manual_seed(1234 + epoch)
        val_loss_sum, val_count = 0.0, 0
        with torch.no_grad():
            for start in range(0, n_val, BATCH_SIZE):
                xv = x_val[start:start + BATCH_SIZE]
                cv = c_val[start:start + BATCH_SIZE]
                b  = xv.shape[0]
                t  = torch.randint(0, TIMESTEPS, (b,), generator=val_gen, device=DEVICE)
                noise = torch.randn(xv.shape, generator=val_gen, device=DEVICE)
                x_t, _ = q_sample(xv, t, sched, noise=noise)
                with autocast_ctx():
                    loss = criterion(model(x_t, t, cv), noise)
                val_loss_sum += loss.item() * b; val_count += b
        epoch_val_loss = val_loss_sum / val_count
        val_loss_history.append(epoch_val_loss)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:4d} | Train {epoch_train_loss:.5f} | "
                  f"Val {epoch_val_loss:.5f} | {time.time()-t0:.0f}s elapsed")

        if epoch % CHECKPOINT_EVERY == 0:
            torch.save(model.state_dict(),
                       os.path.join(WEIGHTS_DIR,
                                    WEIGHTS_EPOCH_FMT.format(epoch=epoch)))

    torch.save(model.state_dict(), os.path.join(WEIGHTS_DIR, WEIGHTS_FINAL))
    np.savez(os.path.join(LOSSES_DIR, LOSS_HIST_FILE),
             train=np.array(train_loss_history), val=np.array(val_loss_history))

    plt.figure()
    plt.plot(train_loss_history, label="Train loss")
    plt.plot(val_loss_history,   label="Validation loss")
    plt.xlabel("Epoch"); plt.ylabel("MSE loss")
    plt.title("DDPM loss — UNet conditional (CFG)")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(os.path.join(LOSSES_DIR, LOSS_PLOT_FILE), dpi=120)
    print("Saved weights, stats, losses, and loss curve.")


# =============================================================================
# 9. Smoke test
# =============================================================================

def _smoke_test():
    print(f"[smoke-UNet] device = {DEVICE}")
    x_train, c_train, _, _, c_mean, _ = load_dataset()
    print(f"[smoke-UNet] dataset: {x_train.shape[0]} train samples")

    idx = torch.randperm(x_train.shape[0], device=DEVICE)[:8]
    x0, c = x_train[idx], c_train[idx]

    model = EpsNet().to(DEVICE)
    n_attn = (sum(isinstance(b, AttentionBlock) for blocks in model.down_blocks for b in blocks)
              + 1
              + sum(isinstance(b, AttentionBlock) for blocks in model.up_blocks for b in blocks))
    print(f"[smoke-UNet] parameters: "
          f"{sum(p.numel() for p in model.parameters()):,}")

    mask = torch.rand(x0.shape[0], device=DEVICE) < P_UNCOND
    c_in = c.clone(); c_in[mask] = 0.0

    t = torch.randint(0, TIMESTEPS, (x0.shape[0],), device=DEVICE)
    x_t, noise = q_sample(x0, t, make_diffusion_schedule())
    with autocast_ctx():
        pred = model(x_t, t, c_in)
        loss = nn.MSELoss()(pred, noise)
    loss.backward()

    assert pred.shape == x0.shape and torch.isfinite(loss)
    # At init, the model should output ~0 (because last conv is zero-init),
    # so loss ≈ MSE(0, noise) ≈ 1.0 (variance of standard normal).
    print(f"[smoke-UNet] output={tuple(pred.shape)}, loss={loss.item():.5f} "
          f"(~1.0 expected at init due to zero-init final conv)")
    print(f"[smoke-UNet] CH_MULT={CH_MULT}, N_RES_PER_LEVEL={N_RES_PER_LEVEL}, "
          f"COND_DIM={COND_DIM}, CFG masked {mask.sum().item()}/{len(mask)}")
    print(f"[smoke-UNet] attention at resolutions {tuple(ATTN_RESOLUTIONS)} "
          f"({n_attn} attn blocks total)")
    print("[smoke-UNet] PASSED")


if __name__ == "__main__":
    train()
