"""
Conditional DDPM training on the 16x16 RVE dataset — ResBlock variant.
==================================================================
STANDALONE: does not import from any other training script.

Architecture follows the improved-DDPM (Nichol & Dhariwal) ResBlock:
  - 2D conv backbone (treats RVE as a 1-channel 16x16 image)
  - GroupNorm + SiLU
  - Adaptive GroupNorm modulation:  (1 + scale(c)) * GN(h) + shift(c)
  - Zero-initialized final conv inside each block -> identity at init
  - Residual skip with 1x1 projection when channels change

Conditioning (same as the FFNN/ResNet variants):
  - timestep t  -> sinusoidal embedding -> time MLP -> t_feat (128)
  - C_hom c     -> c_mlp                              -> c_feat (32)
  - cond_feat = cat([t_feat, c_feat]) -> 160-d, fed into every ResBlock
  - Classifier-free guidance: c is zeroed out with probability P_UNCOND

Outputs (results_ResBlock/):
    results_ResBlock/weights/eps_net_ResBlock_final.pth
    results_ResBlock/weights/eps_net_ResBlock_epoch_{N}.pth
    results_ResBlock/weights/c_hom_stats.npz
    results_ResBlock/losses/train_val_losses_ResBlock.npz
    results_ResBlock/losses/loss_curve_ResBlock.png

Run:
    python train_DDPM_ResBlock.py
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
DATA_PATH   = os.path.join("data", "rve_dataset_crystal.npz")
IMG_SIZE    = 64
IMG_DIM     = IMG_SIZE * IMG_SIZE      # only used when flattening for stats

N_USE       = 25000   # how many samples to consume from the dataset file.
TRAIN_SPLIT = 0.8     # fraction of N_USE used for training; the rest is validation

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

# ---- Architecture ----
BASE_CH       = 64    # channel width throughout the backbone
N_RES_BLOCKS  = 4

USE_ATTENTION  = False  # interleave self-attention blocks into the ResBlock backbone (True/False)
ATTN_EVERY     = 2      # insert one attention block after every Nth ResBlock (2 -> after blocks 2,4,6,...)
ATTN_NUM_HEADS = 1      # self-attention heads; must divide BASE_CH. head_dim = BASE_CH/heads;
                        # KEEP head_dim large (64 -> 1 head): the memory-efficient SDPA kernel
                        # (the only one available on this build) is ~3x faster at head_dim 64
                        # than at 16, and has no kernel below head_dim ~8 (falls back to math -> OOM).

GROUPS        = 8     # GroupNorm groups; must divide BASE_CH (e.g. 64/8 = 8 ch/group)
DROPOUT       = 0.1
T_EMB_DIM     = 64
T_FEATURE_DIM = 128
COND_DIM      = T_FEATURE_DIM + C_FEAT_DIM   # 128 + 32 = 160

# ---- Optimization ----
BATCH_SIZE = 256 
EPOCHS     = 500
LR         = 1e-4
SEED       = 0

# ---- Output paths ----
RESULTS_DIR       = "results_ResBlock"
WEIGHTS_DIR       = os.path.join(RESULTS_DIR, "weights")
LOSSES_DIR        = os.path.join(RESULTS_DIR, "losses")
WEIGHTS_FINAL     = "eps_net_ResBlock_final.pth"
WEIGHTS_EPOCH_FMT = "eps_net_ResBlock_epoch_{epoch}.pth"
STATS_FILE        = "c_hom_stats.npz"
LOSS_HIST_FILE    = "train_val_losses_ResBlock.npz"
LOSS_PLOT_FILE    = "loss_curve_ResBlock.png"
CHECKPOINT_EVERY  = 50

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# GPU perf knobs: autotune conv kernels for the fixed 64x64 shape, allow TF32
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
#   h = out_norm(h) * (1 + scale) + shift                 ← AdaGN
#   h = out_layers(h)                     = zero_init_Conv(Dropout(SiLU(h)))
#   return skip(x) + h
#
# The "(1 + scale)" and zero-init final conv mean the residual branch
# returns 0 at init, so the block starts equal to skip(x). This is what
# lets us safely stack many of these without disrupting training.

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
            nn.Linear(cond_dim, 2 * out_ch),    # prod
            # uces (scale, shift)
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
    """Spatial self-attention over the 64x64 feature map (improved-DDPM style).
    Zero-init output projection -> starts as identity, like the ResBlocks."""
    def __init__(self, channels: int, num_heads: int = ATTN_NUM_HEADS,
                 groups: int = GROUPS):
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
        # .contiguous() is REQUIRED here. On this build (Win + Blackwell + torch
        # cu128) flash attention isn't compiled and cuDNN attention is disabled,
        # so the only fused SDPA kernel is the memory-efficient one -- and it
        # rejects the non-contiguous chunk()+transpose() views, silently falling
        # back to the math backend. Math materializes a full 4096x4096 attention
        # matrix per head (~64 GiB at BATCH_SIZE=256) and OOMs. Contiguous q,k,v
        # let the linear-memory efficient kernel run (~10.6 GB peak at B=256).
        q = q.transpose(-2, -1).contiguous()               # (B, H, T, ch)
        k = k.transpose(-2, -1).contiguous()
        v = v.transpose(-2, -1).contiguous()
        out = F.scaled_dot_product_attention(q, k, v)      # (B, H, T, ch)
        out = out.transpose(-2, -1).reshape(b, c, h * w)   # (B, C, T)
        out = self.proj_out(out)
        return (xf + out).reshape(b, c, h, w)


# =============================================================================
# 5. EpsNet — full ResBlock noise predictor
# =============================================================================
#
# Pipeline:
#   x_t (B, 16, 16) -> unsqueeze -> (B, 1, 16, 16)
#   stem: Conv2d(1, BASE_CH, 3) -> (B, BASE_CH, 16, 16)
#
#   t  -> SinusoidalEmb -> time_mlp -> t_feat (B, 128)
#   c  -> c_mlp -> c_feat (B, 32)
#   cond_feat = cat([t_feat, c_feat]) (B, 160)
#
#   for i in range(N_RES_BLOCKS):  h = ResBlock(h, cond_feat)
#
#   head: GN -> SiLU -> zero_init_Conv2d(BASE_CH, 1, 3) -> (B, 1, 16, 16)
#   squeeze channel -> (B, 16, 16)

class EpsNet(nn.Module):
    def __init__(self,
                 img_size: int = IMG_SIZE,
                 base_ch: int = BASE_CH,
                 n_blocks: int = N_RES_BLOCKS,
                 t_emb_dim: int = T_EMB_DIM,
                 t_feat_dim: int = T_FEATURE_DIM,
                 c_raw_dim: int = C_RAW_DIM,
                 c_feat_dim: int = C_FEAT_DIM,
                 groups: int = GROUPS,
                 dropout: float = DROPOUT,
                 use_attention: bool = USE_ATTENTION,
                 attn_every: int = ATTN_EVERY,
                 attn_heads: int = ATTN_NUM_HEADS):
        super().__init__()
        self.img_size = img_size
        cond_dim = t_feat_dim + c_feat_dim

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

        # ResBlock backbone, optionally interleaved with self-attention:
        # when use_attention, one AttentionBlock is inserted after every
        # attn_every-th ResBlock (e.g. attn_every=2 -> after blocks 2,4,6,...).
        self.stem = nn.Conv2d(1, base_ch, 3, padding=1)
        self.blocks = nn.ModuleList()
        for i in range(n_blocks):
            self.blocks.append(
                ResBlock(base_ch, base_ch, cond_dim,
                         dropout=dropout, groups=groups))
            if use_attention and (i + 1) % attn_every == 0:
                self.blocks.append(
                    AttentionBlock(base_ch, num_heads=attn_heads, groups=groups))
        self.out_norm = nn.GroupNorm(groups, base_ch)
        self.out_act  = nn.SiLU()
        # zero-init the very last conv so the model predicts ~zero noise at init
        self.out_proj = zero_module(nn.Conv2d(base_ch, 1, 3, padding=1))

    def forward(self, x_t: torch.Tensor, t: torch.Tensor,
                c_norm: torch.Tensor) -> torch.Tensor:
        """
        x_t    : (B, 16, 16)
        t      : (B,)
        c_norm : (B, 4)
        returns predicted noise (B, 16, 16)
        """
        h = x_t.unsqueeze(1)                                  # (B, 1, 16, 16)
        h = self.stem(h)                                      # (B, C, 16, 16)

        t_feat    = self.time_mlp(self.time_emb(t))           # (B, 128)
        c_feat    = self.c_mlp(c_norm)                        # (B,  32)
        cond_feat = torch.cat([t_feat, c_feat], dim=-1)       # (B, 160)

        for blk in self.blocks:
            # ResBlocks are conditioned on cond_feat; AttentionBlocks are not.
            h = blk(h, cond_feat) if isinstance(blk, ResBlock) else blk(h)

        h = self.out_proj(self.out_act(self.out_norm(h)))     # (B, 1, 16, 16)
        return h.squeeze(1)                                    # (B, 16, 16)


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


def load_dataset(path: str = DATA_PATH, seed: int = SEED,
                 n_use: int = N_USE, train_split: float = TRAIN_SPLIT):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset {path} not found. Run generate_dataset.py first.")
    d = np.load(path)
    rho_all   = torch.from_numpy(d["rho"]).float() * 2.0 - 1.0
    # Two dataset schemas are supported; both yield the 4-vector [C11, C12, C22, C33]:
    #   - downloaded: properties_raw = [C11, C12, C22, C33, volume_fraction]
    #   - home-generated: full 3x3 C_hom tensor (pull the 4 components by index)
    if "properties_raw" in d:
        c_raw_all = torch.from_numpy(d["properties_raw"][:, :4]).float()
    else:
        C_all = torch.from_numpy(d["C_hom"]).float()
        c_raw_all = C_all[:, [0, 0, 1, 2], [0, 1, 1, 2]]

    N_available = rho_all.shape[0]
    if n_use > N_available:
        raise ValueError(
            f"N_USE = {n_use} but {path} only has {N_available} samples. "
            f"Lower N_USE or regenerate a larger dataset.")
    if n_use < 10:
        raise ValueError(f"N_USE = {n_use} is too small to train meaningfully.")

    # Take the FIRST n_use samples in file order (deterministic; the generator
    # already produced them in random (vf, length_scale) order).
    rho   = rho_all[:n_use]
    c_raw = c_raw_all[:n_use]

    # Shuffle the chosen subset, then split train / val.
    N       = rho.shape[0]
    perm    = torch.randperm(N, generator=torch.Generator().manual_seed(seed))
    n_train = int(train_split * N)
    tr_idx, val_idx = perm[:n_train], perm[n_train:]

    print(f"  Dataset: using {N} of {N_available} available samples  "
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

    print(f"EpsNet (ResBlock conditional) parameters: "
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
    plt.title("DDPM loss — ResBlock conditional (CFG)")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(os.path.join(LOSSES_DIR, LOSS_PLOT_FILE), dpi=120)
    print("Saved weights, stats, losses, and loss curve.")


# =============================================================================
# 9. Smoke test
# =============================================================================

def _smoke_test():
    print(f"[smoke-ResBlock] device = {DEVICE}")
    x_train, c_train, _, _, c_mean, _ = load_dataset()
    print(f"[smoke-ResBlock] dataset: {x_train.shape[0]} train samples")

    idx = torch.randperm(x_train.shape[0], device=DEVICE)[:8]
    x0, c = x_train[idx], c_train[idx]

    model = EpsNet().to(DEVICE)
    print(f"[smoke-ResBlock] parameters: "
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
    print(f"[smoke-ResBlock] output={tuple(pred.shape)}, loss={loss.item():.5f} "
          f"(~1.0 expected at init due to zero-init final conv)")
    n_attn = sum(1 for blk in model.blocks if isinstance(blk, AttentionBlock))
    print(f"[smoke-ResBlock] BASE_CH={BASE_CH}, N_RES_BLOCKS={N_RES_BLOCKS}, "
          f"COND_DIM={COND_DIM}, CFG masked {mask.sum().item()}/{len(mask)}")
    print(f"[smoke-ResBlock] USE_ATTENTION={USE_ATTENTION} "
          f"(attn blocks: {n_attn}, every {ATTN_EVERY} resblocks, "
          f"{ATTN_NUM_HEADS} heads)")
    print("[smoke-ResBlock] PASSED")


if __name__ == "__main__":
    train()
