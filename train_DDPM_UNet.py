"""
Train a conditional DDPM (UNet) that generates 64x64 RVEs for a target stiffness.

- UNet 64 -> 32 -> 16 -> 8, self-attention at 16x16 and 8x8.
- Condition: [C11, C12, C22, C33] -> MLP, combined with the timestep embedding,
  injected in every ResBlock via adaptive GroupNorm.
- Classifier-free guidance: the condition is dropped with probability P_UNCOND.

Outputs go to results_UNet/ (weights/, losses/). Run: python train_DDPM_UNet.py
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # avoid OpenMP libiomp5md.dll clash (conda MKL + pip torch)
import copy
import json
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
DATA_PATH   = os.path.join("dataset", "rve_dataset_64_unique.npz")
IMG_SIZE    = 64
IMG_DIM     = IMG_SIZE * IMG_SIZE

N_USE       = 85000   # samples used (train + val)
TRAIN_SPLIT = 0.8     # train fraction; the rest is validation
DATA_SEED   = 10      # seed for picking the N_USE subset and the train/val split
GPU_DATA_UINT8 = True   # keep images on the GPU as uint8 (saves VRAM, same results)

# ---- Dataset mixing (off) ----
MIX_DATASETS = False
DATASETS = [
    (DATA_PATH,                                   0.8),   # 80% 2D Orthotripic
    (os.path.join("data", "rve_dataset_crystal.npz"),     0.2),   # 20% crystal
]

# ---- Conditioning on [C11, C12, C22, C33] ----
C_RAW_DIM  = 4
C_FEAT_DIM = 32
P_UNCOND   = 0.10     # probability of dropping the condition (CFG)

# ---- Diffusion schedule ----
TIMESTEPS  = 1000
BETA_START = 1e-4 * 1000 / TIMESTEPS
BETA_END   = 0.02 * 1000 / TIMESTEPS

# ---- Architecture (UNet) ----
BASE_CH          = 32              # channels at 64x64
CH_MULT          = (1, 2, 4, 12)   # width multiplier per level (64, 32, 16, 8); (1,2,4,4) = 4.8M model
N_RES_PER_LEVEL  = 1               # ResBlocks per encoder level (decoder uses N+1)
ATTN_RESOLUTIONS = (16, 8)         # self-attention at these sizes
ATTN_HEAD_DIM    = 64              # channels per attention head
GROUPS           = 8               # GroupNorm groups
DROPOUT          = 0.1
T_EMB_DIM        = 64
T_FEATURE_DIM    = 128
COND_DIM         = T_FEATURE_DIM + C_FEAT_DIM

# ---- Optional variants (kept off) ----
CIRCULAR_PAD           = False     # periodic padding in every 3x3 conv
CROSS_ATTN             = False     # pixels cross-attend to the 4 C_hom tokens
CROSS_ATTN_RESOLUTIONS = (16, 8)
CTX_DIM                = 64
RUN_TAG                = ""        # "" -> results_UNet/; None -> name from the flags

# ---- Optimization ----
BATCH_SIZE = 192      # 192 for the 21.7M model, 256 for the 4.8M model
EPOCHS     = 550
LR         = 1e-4
SEED       = 0
LR_DECAY      = True  # cosine-decay LR to LR_MIN over the last LR_DECAY_FRAC of epochs
LR_DECAY_FRAC = 0.2
LR_MIN        = 1e-6
EMA_DECAY     = 0.999 # EMA of the weights, updated every step
TRAIN_EMA     = True  # also save EMA weights

# ---- Output paths ----
RESULTS_BASE      = "results_UNet"
WEIGHTS_FINAL     = "eps_net_UNet_final.pth"
WEIGHTS_EPOCH_FMT = "eps_net_UNet_epoch_{epoch}.pth"
WEIGHTS_EMA_FINAL = "eps_net_UNet_ema_final.pth"
WEIGHTS_EMA_EPOCH_FMT = "eps_net_UNet_ema_epoch_{epoch}.pth"
STATS_FILE        = "c_hom_stats.npz"
CONFIG_FILE       = "model_config.json"
LOSS_HIST_FILE    = "train_val_losses_UNet.npz"
LOSS_PLOT_FILE    = "loss_curve_UNet.png"
CHECKPOINT_EVERY  = 50

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# GPU speed: autotune convs, allow TF32
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


# =============================================================================
# 2. Helpers
# =============================================================================

def zero_module(module: nn.Module) -> nn.Module:
    """Zero all parameters (block starts as identity)."""
    for p in module.parameters():
        p.detach().zero_()
    return module


def autocast_ctx():
    """BF16 autocast on CUDA (Tensor Cores); no-op on CPU."""
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                          enabled=(DEVICE.type == "cuda"))


def rho_to_float(rho: torch.Tensor) -> torch.Tensor:
    """uint8 {0,1} -> float [-1, 1]; float input is returned as is."""
    return rho.float() * 2.0 - 1.0 if rho.dtype == torch.uint8 else rho


def lr_at(epoch: int, lr_decay=None) -> float:
    """LR for a 1-based epoch: constant, then cosine decay to LR_MIN if LR_DECAY."""
    if lr_decay is None:
        lr_decay = LR_DECAY
    start = EPOCHS * (1.0 - LR_DECAY_FRAC)
    if not lr_decay or epoch <= start:
        return LR
    p = (epoch - start) / (EPOCHS - start)                  # (0, 1]
    return LR_MIN + 0.5 * (LR - LR_MIN) * (1.0 + math.cos(math.pi * p))


def ema_update_(ema_model: nn.Module, model: nn.Module, step: int):
    """ema <- d * ema + (1 - d) * model, with a warmup on d."""
    d = min(EMA_DECAY, (1.0 + step) / (10.0 + step))
    with torch.no_grad():
        torch._foreach_lerp_(list(ema_model.parameters()),
                             list(model.parameters()), 1.0 - d)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.copy_(b)


# model_config.json: schedule keys, and the training-settings record
SCHEDULE_KEYS = ("timesteps", "beta_start", "beta_end")
TRAINING_KEY  = "training"


def resolve_run_tag(run_tag=RUN_TAG, circular_pad=CIRCULAR_PAD,
                    cross_attn=CROSS_ATTN, lr_decay=LR_DECAY) -> str:
    """run_tag if given, else a name built from the flags."""
    if run_tag is not None:
        return run_tag
    parts = ["null-time_only"]
    if circular_pad:
        parts.append("circ")
    if cross_attn:
        parts.append("xattn")
    if lr_decay:
        parts.append("lrdecay")
    return "_".join(parts)


def run_dirs(run_tag=RUN_TAG):
    """-> (results_dir, weights_dir, losses_dir). Tag "" -> results_UNet/."""
    tag = resolve_run_tag(run_tag)
    results_dir = f"{RESULTS_BASE}_{tag}" if tag else RESULTS_BASE
    return (results_dir,
            os.path.join(results_dir, "weights"),
            os.path.join(results_dir, "losses"))


def model_config() -> dict:
    """EpsNet arguments + schedule, saved so the sampler can rebuild the model."""
    return {
        "img_size": IMG_SIZE, "base_ch": BASE_CH, "ch_mult": CH_MULT,
        "n_res_per_level": N_RES_PER_LEVEL, "attn_resolutions": ATTN_RESOLUTIONS,
        "attn_head_dim": ATTN_HEAD_DIM, "t_emb_dim": T_EMB_DIM,
        "t_feat_dim": T_FEATURE_DIM, "c_raw_dim": C_RAW_DIM,
        "c_feat_dim": C_FEAT_DIM, "groups": GROUPS, "dropout": DROPOUT,
        "null_cond": "time_only",
        "circular_pad": CIRCULAR_PAD,
        "cross_attn": CROSS_ATTN, "cross_attn_resolutions": CROSS_ATTN_RESOLUTIONS,
        "ctx_dim": CTX_DIM,
        "timesteps": TIMESTEPS, "beta_start": BETA_START, "beta_end": BETA_END,
    }


def training_config() -> dict:
    """Data and optimization settings, recorded in model_config.json."""
    return {
        "data_path": DATA_PATH, "mix_datasets": MIX_DATASETS,
        "datasets": DATASETS if MIX_DATASETS else None,
        "n_use": N_USE, "train_split": TRAIN_SPLIT, "data_seed": DATA_SEED,
        "p_uncond": P_UNCOND, "batch_size": BATCH_SIZE, "epochs": EPOCHS,
        "lr": LR, "seed": SEED,
        "lr_decay": LR_DECAY, "lr_decay_frac": LR_DECAY_FRAC, "lr_min": LR_MIN,
        "ema_decay": EMA_DECAY, "train_ema": TRAIN_EMA,
    }


def save_model_config(path: str, cfg: dict):
    """Write cfg as JSON (tuples -> lists)."""
    with open(path, "w") as f:
        json.dump({k: list(v) if isinstance(v, tuple) else v
                   for k, v in cfg.items()}, f, indent=2)


def load_model_config(path: str) -> dict:
    """Read a model_config.json (lists -> tuples)."""
    with open(path) as f:
        cfg = json.load(f)
    return {k: tuple(v) if isinstance(v, list) else v for k, v in cfg.items()}


def split_model_config(cfg: dict):
    """-> (EpsNet kwargs, schedule dict) from a model_config dict."""
    model_kwargs = {k: v for k, v in cfg.items()
                    if k not in SCHEDULE_KEYS and k != TRAINING_KEY}
    schedule     = {k: cfg[k] for k in SCHEDULE_KEYS}
    return model_kwargs, schedule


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
# 4. ResBlock with adaptive GroupNorm: GN(h) * (1 + scale) + shift
# =============================================================================
# The last conv is zero-initialized, so the block starts as identity.

class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int,
                 dropout: float = DROPOUT, groups: int = GROUPS,
                 padding_mode: str = "zeros"):
        super().__init__()
        self.in_layers = nn.Sequential(
            nn.GroupNorm(groups, in_ch),
            nn.SiLU(),
            nn.Conv2d(in_ch, out_ch, 3, padding=1, padding_mode=padding_mode),
        )
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 2 * out_ch),    # produces (scale, shift)
        )
        self.out_norm   = nn.GroupNorm(groups, out_ch)
        self.out_layers = nn.Sequential(
            nn.SiLU(),
            nn.Dropout(dropout),
            zero_module(nn.Conv2d(out_ch, out_ch, 3, padding=1,
                                  padding_mode=padding_mode)),
        )
        self.skip = (nn.Identity() if in_ch == out_ch
                     else nn.Conv2d(in_ch, out_ch, 1))

    def forward(self, x: torch.Tensor, cond_feat: torch.Tensor) -> torch.Tensor:
        h    = self.in_layers(x)
        emb  = self.emb_layers(cond_feat)[:, :, None, None]
        scale, shift = emb.chunk(2, dim=1)
        h    = self.out_norm(h) * (1.0 + scale) + shift          # AdaGN
        h    = self.out_layers(h)
        return self.skip(x) + h


# =============================================================================
# 4b. Self-attention block
# =============================================================================

class AttentionBlock(nn.Module):
    """Spatial self-attention; zero-init output so it starts as identity."""
    def __init__(self, channels: int, num_heads: int = 1, groups: int = GROUPS):
        super().__init__()
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        self.num_heads = num_heads
        self.norm      = nn.GroupNorm(groups, channels)
        self.qkv       = nn.Conv1d(channels, channels * 3, 1)
        self.proj_out  = zero_module(nn.Conv1d(channels, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        xf  = x.reshape(b, c, h * w)                       # (B, C, T)
        qkv = self.qkv(self.norm(xf))
        ch  = c // self.num_heads
        qkv = qkv.reshape(b, self.num_heads, 3 * ch, h * w)
        q, k, v = qkv.chunk(3, dim=2)
        # .contiguous() keeps the memory-efficient attention kernel usable
        q = q.transpose(-2, -1).contiguous()               # (B, H, T, ch)
        k = k.transpose(-2, -1).contiguous()
        v = v.transpose(-2, -1).contiguous()
        out = F.scaled_dot_product_attention(q, k, v)      # (B, H, T, ch)
        out = out.transpose(-2, -1).reshape(b, c, h * w)   # (B, C, T)
        out = self.proj_out(out)
        return (xf + out).reshape(b, c, h, w)


# =============================================================================
# 4b'. Cross-attention to the C_hom tokens (only used with CROSS_ATTN)
# =============================================================================

class CrossAttentionBlock(nn.Module):
    """Pixels attend to the 4 stiffness tokens; zero-init output."""
    def __init__(self, channels: int, ctx_dim: int, num_heads: int = 1,
                 groups: int = GROUPS):
        super().__init__()
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        self.num_heads = num_heads
        self.norm      = nn.GroupNorm(groups, channels)
        self.q         = nn.Conv1d(channels, channels, 1)
        self.kv        = nn.Linear(ctx_dim, 2 * channels)
        self.proj_out  = zero_module(nn.Conv1d(channels, channels, 1))

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        s   = ctx.shape[1]
        ch  = c // self.num_heads
        xf  = x.reshape(b, c, h * w)
        q   = self.q(self.norm(xf))
        q   = q.reshape(b, self.num_heads, ch, h * w)
        k, v = self.kv(ctx).chunk(2, dim=-1)
        k   = k.reshape(b, s, self.num_heads, ch)
        v   = v.reshape(b, s, self.num_heads, ch)
        q = q.transpose(-2, -1).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-2, -1).reshape(b, c, h * w)
        out = self.proj_out(out)
        return (xf + out).reshape(b, c, h, w)


# =============================================================================
# 4c. Down / Up sampling
# =============================================================================

class Downsample(nn.Module):
    """Halve H, W (stride-2 conv)."""
    def __init__(self, channels: int, padding_mode: str = "zeros"):
        super().__init__()
        self.op = nn.Conv2d(channels, channels, 3, stride=2, padding=1,
                            padding_mode=padding_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class Upsample(nn.Module):
    """Double H, W (nearest + conv)."""
    def __init__(self, channels: int, padding_mode: str = "zeros"):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1,
                              padding_mode=padding_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


# =============================================================================
# 5. UNet noise predictor
# =============================================================================
# cond_feat = [time features (128), C_hom features (32)] goes to every ResBlock.
# Encoder -> 8x8 bottleneck (ResBlock, attention, ResBlock) -> decoder with
# skip connections. Dropped rows (CFG) get C_hom features = 0.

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
                 dropout: float = DROPOUT,
                 null_cond: str = "time_only",   # only supported CFG null mode
                 circular_pad: bool = CIRCULAR_PAD,
                 cross_attn: bool = CROSS_ATTN,
                 cross_attn_resolutions=CROSS_ATTN_RESOLUTIONS,
                 ctx_dim: int = CTX_DIM):
        super().__init__()
        if null_cond != "time_only":
            raise ValueError(
                f"null_cond={null_cond!r}: only 'time_only' is supported (the 'zeros' and "
                f"'learned' CFG null modes were removed on 2026-10-24), so this run can't be loaded")
        self.img_size   = img_size
        self.cross_attn = cross_attn
        cond_dim = t_feat_dim + c_feat_dim
        attn_resolutions  = set(attn_resolutions)
        xattn_resolutions = set(cross_attn_resolutions) if cross_attn else set()
        pad_mode = "circular" if circular_pad else "zeros"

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

        # One token per C_hom component (cross-attention only)
        if cross_attn:
            self.c_val_proj = nn.Sequential(
                nn.Linear(1, ctx_dim), nn.SiLU(),
                nn.Linear(ctx_dim, ctx_dim),
            )
            self.c_comp_emb = nn.Parameter(torch.randn(c_raw_dim, ctx_dim) * 0.02)
            self.ctx_norm   = nn.LayerNorm(ctx_dim)

        def make_attn(channels):
            return AttentionBlock(channels,
                                  num_heads=max(1, channels // attn_head_dim),
                                  groups=groups)

        def make_xattn(channels):
            return CrossAttentionBlock(channels, ctx_dim,
                                       num_heads=max(1, channels // attn_head_dim),
                                       groups=groups)

        def res_block(in_ch, out_ch):
            return ResBlock(in_ch, out_ch, cond_dim, dropout=dropout, groups=groups,
                            padding_mode=pad_mode)

        n_levels = len(ch_mult)

        # ---- Encoder (skip_chs tracks the skip widths for the decoder) ----
        self.stem = nn.Conv2d(1, base_ch, 3, padding=1, padding_mode=pad_mode)
        self.down_blocks = nn.ModuleList()
        skip_chs = [base_ch]
        ch  = base_ch
        res = img_size
        for level, mult in enumerate(ch_mult):
            out_ch = base_ch * mult
            for _ in range(n_res_per_level):
                blocks = [res_block(ch, out_ch)]
                ch = out_ch
                if res in attn_resolutions:
                    blocks.append(make_attn(ch))
                if res in xattn_resolutions:
                    blocks.append(make_xattn(ch))
                self.down_blocks.append(nn.ModuleList(blocks))
                skip_chs.append(ch)
            if level != n_levels - 1:
                self.down_blocks.append(nn.ModuleList([Downsample(ch, pad_mode)]))
                skip_chs.append(ch)
                res //= 2

        # ---- Middle (bottleneck) ----
        self.mid_block1 = res_block(ch, ch)
        self.mid_attn   = make_attn(ch)
        self.mid_xattn  = make_xattn(ch) if res in xattn_resolutions else None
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
                if res in xattn_resolutions:
                    blocks.append(make_xattn(ch))
                if level != 0 and i == n_res_per_level:
                    blocks.append(Upsample(ch, pad_mode))
                    res *= 2
                self.up_blocks.append(nn.ModuleList(blocks))

        # ---- Head ----
        self.out_norm = nn.GroupNorm(groups, ch)
        self.out_act  = nn.SiLU()
        # zero-init: predicts zero noise at init
        self.out_proj = zero_module(nn.Conv2d(ch, 1, 3, padding=1,
                                              padding_mode=pad_mode))

    @staticmethod
    def _xattn(blk, h, ctx, xattn_skip):
        # dropped rows (xattn_skip) bypass cross-attention
        out = blk(h, ctx)
        if xattn_skip is None:
            return out
        return torch.where(xattn_skip[:, None, None, None], h, out)

    @staticmethod
    def _run(blocks, h, cond_feat, ctx, xattn_skip=None):
        # only ResBlocks (and cross-attention) take the condition
        for blk in blocks:
            if isinstance(blk, ResBlock):
                h = blk(h, cond_feat)
            elif isinstance(blk, CrossAttentionBlock):
                h = EpsNet._xattn(blk, h, ctx, xattn_skip)
            else:
                h = blk(h)
        return h

    def forward(self, x_t: torch.Tensor, t: torch.Tensor,
                c_norm: torch.Tensor, drop_mask=None) -> torch.Tensor:
        """x_t (B, 64, 64), t (B,), c_norm (B, 4), drop_mask (B,) bool: True =
        drop the condition (CFG). Returns the predicted noise (B, 64, 64)."""
        h = x_t.unsqueeze(1)

        t_feat    = self.time_mlp(self.time_emb(t))
        c_feat    = self.c_mlp(c_norm)
        if drop_mask is not None:
            # dropped rows: no condition, only the timestep
            c_feat = torch.where(drop_mask[:, None], torch.zeros_like(c_feat), c_feat)
        cond_feat = torch.cat([t_feat, c_feat], dim=-1)

        ctx = None
        xattn_skip = None
        if self.cross_attn:
            ctx = self.c_val_proj(c_norm.unsqueeze(-1))
            ctx = self.ctx_norm(ctx + self.c_comp_emb)
            xattn_skip = drop_mask

        # Encoder (collect skips)
        h  = self.stem(h)
        hs = [h]
        for blocks in self.down_blocks:
            h = self._run(blocks, h, cond_feat, ctx, xattn_skip)
            hs.append(h)

        # Middle
        h = self.mid_block1(h, cond_feat)
        h = self.mid_attn(h)
        if self.mid_xattn is not None:
            h = self._xattn(self.mid_xattn, h, ctx, xattn_skip)
        h = self.mid_block2(h, cond_feat)

        # Decoder (concatenate skips)
        for blocks in self.up_blocks:
            h = torch.cat([h, hs.pop()], dim=1)
            h = self._run(blocks, h, cond_feat, ctx, xattn_skip)

        h = self.out_proj(self.out_act(self.out_norm(h)))
        return h.squeeze(1)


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
    """(N,3,3) -> (N,6) upper triangle (unused)."""
    return c_hom_batch[:, [0, 0, 1, 0, 1, 2], [0, 1, 1, 2, 2, 2]]


def _read_rho_c(path: str):
    """Load one .npz -> (rho, [C11, C12, C22, C33])."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset {path} not found. Run a generate_dataset*.py first.")
    d = np.load(path)
    if GPU_DATA_UINT8:
        rho = torch.from_numpy(d["rho"]).to(torch.uint8)
    else:
        rho = torch.from_numpy(d["rho"]).float() * 2.0 - 1.0
    if "properties_raw" in d:
        c_raw = torch.from_numpy(d["properties_raw"][:, :4]).float()
    else:
        C = torch.from_numpy(d["C_hom"]).float()
        c_raw = C[:, [0, 0, 1, 2], [0, 1, 1, 2]]
    return rho, c_raw


def _mix_counts(weights, n_use: int):
    """Split n_use samples across datasets by weight."""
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
                 path: str = DATA_PATH, data_seed=DATA_SEED):
    if n_use < 10:
        raise ValueError(f"N_USE = {n_use} is too small to train meaningfully.")

    sources = list(datasets) if mix else [(path, 1.0)]
    counts  = _mix_counts([w for _, w in sources], n_use)

    if mix:
        print(f"  Mixing {len(sources)} datasets into {n_use} samples:")

    # random subset with data_seed (None: first samples in file order)
    rho_parts, c_parts = [], []
    for (p, w), n_i in zip(sources, counts):
        rho_i, c_i = _read_rho_c(p)
        avail = rho_i.shape[0]
        if n_i > avail:
            raise ValueError(
                f"Need {n_i} samples from {p} but it only has {avail}. "
                f"Lower N_USE or this dataset's mix weight.")
        if data_seed is None:
            idx = torch.arange(n_i)
        else:
            gen = torch.Generator().manual_seed(data_seed)
            idx = torch.randperm(avail, generator=gen)[:n_i]
        rho_parts.append(rho_i[idx])
        c_parts.append(c_i[idx])
        if mix:
            print(f"    {p}: {n_i} / {avail} samples ({n_i / n_use:.0%})")
    rho   = torch.cat(rho_parts, dim=0)
    c_raw = torch.cat(c_parts, dim=0)

    # train / val split (same seed -> same split)
    N         = rho.shape[0]
    split_seed = seed if data_seed is None else data_seed
    perm       = torch.randperm(N, generator=torch.Generator().manual_seed(split_seed))
    n_train    = int(train_split * N)
    tr_idx, val_idx = perm[:n_train], perm[n_train:]

    src_desc = "mixed datasets" if mix else os.path.basename(path)
    sel_desc = ("first N in file order" if data_seed is None
                else f"random subset, DATA_SEED={data_seed}")
    print(f"  Dataset ({src_desc}): using {N} samples [{sel_desc}]  "
          f"(train {len(tr_idx)} / val {len(val_idx)}, split={train_split:.2f})")

    c_mean = c_raw[tr_idx].mean(0)
    c_std  = c_raw[tr_idx].std(0)
    c_norm = (c_raw - c_mean) / c_std   # normalized with train-set stats

    # keep the whole dataset on the GPU (no DataLoader)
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

    cfg = model_config()
    model_kwargs, _ = split_model_config(cfg)
    model     = EpsNet(**model_kwargs).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    sched     = make_diffusion_schedule()
    ema_model = (copy.deepcopy(model).eval().requires_grad_(False)
                 if TRAIN_EMA else None)
    ema_step  = 0

    print(f"UNet parameters: "
          f"{sum(p.numel() for p in model.parameters()):,}")
    print(f"Variant: CIRCULAR_PAD={CIRCULAR_PAD}, CROSS_ATTN={CROSS_ATTN}")

    results_dir, weights_dir, losses_dir = run_dirs(RUN_TAG)
    print(f"Run directory: {results_dir}")
    os.makedirs(weights_dir, exist_ok=True)
    os.makedirs(losses_dir,  exist_ok=True)
    np.savez(os.path.join(weights_dir, STATS_FILE),
             c_mean=c_mean.numpy(), c_std=c_std.numpy())
    save_model_config(os.path.join(weights_dir, CONFIG_FILE),
                      {**cfg, TRAINING_KEY: training_config()})

    train_loss_history, val_loss_history = [], []
    val_uncond_history, val_gap_t_history = [], []
    val_ema_history, lr_history = [], []
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        lr = lr_at(epoch)
        for group in optimizer.param_groups:
            group["lr"] = lr
        lr_history.append(lr)

        # ----- TRAIN -----
        model.train()
        epoch_train_loss, n_batches = 0.0, 0
        perm = torch.randperm(n_train, device=DEVICE)
        for start in range(0, n_train, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            x0, c = rho_to_float(x_train[idx]), c_train[idx]
            B = x0.shape[0]
            mask = torch.rand(B, device=DEVICE) < P_UNCOND   # CFG condition drop

            t = torch.randint(0, TIMESTEPS, (B,), device=DEVICE)
            x_t, noise = q_sample(x0, t, sched)
            with autocast_ctx():
                loss = criterion(model(x_t, t, c, drop_mask=mask), noise)

            optimizer.zero_grad();
            loss.backward();
            optimizer.step()
            if TRAIN_EMA:
                ema_update_(ema_model, model, ema_step); ema_step += 1
            epoch_train_loss += loss.item(); n_batches += 1
        epoch_train_loss /= n_batches
        train_loss_history.append(epoch_train_loss)

        # ----- VALIDATION -----
        # conditional and unconditional loss on the same noise; their gap shows
        # how much the model uses the condition
        model.eval()
        n_val = x_val.shape[0]
        val_gen = torch.Generator(device=DEVICE).manual_seed(1234 + epoch)
        val_loss_sum, val_uncond_sum, val_ema_sum, val_count = 0.0, 0.0, 0.0, 0
        gap_sum = torch.zeros(3, device=DEVICE)    # gap per timestep third
        gap_cnt = torch.zeros(3, device=DEVICE)
        with torch.no_grad():
            for start in range(0, n_val, BATCH_SIZE):
                xv = rho_to_float(x_val[start:start + BATCH_SIZE])
                cv = c_val[start:start + BATCH_SIZE]
                b  = xv.shape[0]
                t  = torch.randint(0, TIMESTEPS, (b,), generator=val_gen, device=DEVICE)
                noise = torch.randn(xv.shape, generator=val_gen, device=DEVICE)
                x_t, _ = q_sample(xv, t, sched, noise=noise)
                drop_all = torch.ones(b, dtype=torch.bool, device=DEVICE)
                with autocast_ctx():
                    eps_c = model(x_t, t, cv)
                    eps_u = model(x_t, t, cv, drop_mask=drop_all)
                    if TRAIN_EMA:
                        eps_e = ema_model(x_t, t, cv)
                mse_c = (eps_c.float() - noise).pow(2).mean(dim=(1, 2))
                mse_u = (eps_u.float() - noise).pow(2).mean(dim=(1, 2))
                bucket = (t * 3) // TIMESTEPS
                gap_sum += torch.bincount(bucket, weights=mse_u - mse_c, minlength=3)
                gap_cnt += torch.bincount(bucket, minlength=3)
                val_loss_sum   += mse_c.sum().item()
                val_uncond_sum += mse_u.sum().item()
                if TRAIN_EMA:
                    val_ema_sum += (eps_e.float() - noise).pow(2).mean(dim=(1, 2)).sum().item()
                val_count      += b
        epoch_val_loss    = val_loss_sum / val_count
        epoch_val_uncond  = val_uncond_sum / val_count
        epoch_val_ema     = val_ema_sum / val_count if TRAIN_EMA else None
        epoch_val_gap_t   = (gap_sum / gap_cnt).cpu().numpy()
        val_loss_history.append(epoch_val_loss)
        val_uncond_history.append(epoch_val_uncond)
        if TRAIN_EMA:
            val_ema_history.append(epoch_val_ema)
        val_gap_t_history.append(epoch_val_gap_t)

        if epoch % 10 == 0 or epoch == 1:
            g = epoch_val_gap_t
            ema_txt = f"Val-EMA {epoch_val_ema:.5f} | " if TRAIN_EMA else ""
            print(f"Epoch {epoch:4d} | Train {epoch_train_loss:.5f} | "
                  f"Val {epoch_val_loss:.5f} | {ema_txt}"
                  f"LR {lr:.2e} | {time.time()-t0:.0f}s elapsed")


        if epoch % CHECKPOINT_EVERY == 0:
            torch.save(model.state_dict(),
                       os.path.join(weights_dir,
                                    WEIGHTS_EPOCH_FMT.format(epoch=epoch)))
            if TRAIN_EMA:
                torch.save(ema_model.state_dict(),
                           os.path.join(weights_dir,
                                        WEIGHTS_EMA_EPOCH_FMT.format(epoch=epoch)))

    torch.save(model.state_dict(), os.path.join(weights_dir, WEIGHTS_FINAL))
    if TRAIN_EMA:
        torch.save(ema_model.state_dict(), os.path.join(weights_dir, WEIGHTS_EMA_FINAL))
    hist = dict(train=np.array(train_loss_history), val=np.array(val_loss_history),
                val_uncond=np.array(val_uncond_history),
                val_gap_t=np.array(val_gap_t_history),
                lr=np.array(lr_history))
    if TRAIN_EMA:
        hist["val_ema"] = np.array(val_ema_history)
    np.savez(os.path.join(losses_dir, LOSS_HIST_FILE), **hist)

    plt.figure()
    plt.plot(train_loss_history, label="Train loss")
    plt.plot(val_loss_history,   label="Validation loss")
    plt.xlabel("Epoch"); plt.ylabel("MSE loss")
    plt.title("DDPM loss — UNet conditional (CFG)")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(os.path.join(losses_dir, LOSS_PLOT_FILE), dpi=120)
    print(f"Saved weights, stats, config, losses, and loss curve to {results_dir}.")


# =============================================================================
# 9. Smoke test
# =============================================================================

def _randomize_(model: nn.Module, std: float = 0.02) -> nn.Module:
    """Random weights, so the output is not trivially 0."""
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, std)
    return model


def _smoke_test():
    """Quick checks: forward/backward, dropped rows ignore c, shift equivariance,
    checkpoint loading, LR schedule and EMA update."""
    print(f"[smoke-UNet] device = {DEVICE}")
    try:
        x_train, c_train, *_ = load_dataset()
        print(f"[smoke-UNet] dataset: {x_train.shape[0]} train samples")
        idx = torch.randperm(x_train.shape[0], device=DEVICE)[:8]
        x0, c = rho_to_float(x_train[idx]), c_train[idx]
    except FileNotFoundError as e:
        print(f"[smoke-UNet] {e}\n[smoke-UNet] -> using random tensors instead")
        x0 = torch.randint(0, 2, (8, IMG_SIZE, IMG_SIZE), device=DEVICE).float() * 2 - 1
        c  = torch.randn(8, C_RAW_DIM, device=DEVICE)

    B   = x0.shape[0]
    gen = torch.Generator(device=DEVICE).manual_seed(SEED)
    t   = torch.randint(0, TIMESTEPS, (B,), generator=gen, device=DEVICE)
    x_t, noise = q_sample(x0, t, make_diffusion_schedule(),
                          noise=torch.randn(x0.shape, generator=gen, device=DEVICE))
    c_other   = torch.randn(c.shape, generator=gen, device=DEVICE)
    drop_mask = torch.rand(B, generator=gen, device=DEVICE) < 0.5
    drop_mask[0], drop_mask[1] = True, False
    drop_all  = torch.ones(B, dtype=torch.bool, device=DEVICE)
    down      = 2 ** (len(CH_MULT) - 1)
    shifts    = (down, 3 * down)

    for bad in ("zeros", "learned"):
        try:
            EpsNet(null_cond=bad)
            raise AssertionError(f"null_cond={bad!r} was accepted")
        except ValueError:
            pass
    print("[smoke-UNet] null_cond 'zeros' / 'learned' refused (only 'time_only' exists)")

    configs = [
        ("plain",            dict(circular_pad=False, cross_attn=False)),
        ("circular only",    dict(circular_pad=True,  cross_attn=False)),
        ("cross-attn only",  dict(circular_pad=False, cross_attn=True)),
        ("circular + xattn", dict(circular_pad=True,  cross_attn=True)),
    ]
    n_plain = None
    for name, flags in configs:
        print(f"\n[smoke-UNet] === {name}: {flags} ===")
        torch.manual_seed(SEED)
        model = EpsNet(**flags).to(DEVICE)
        n_par = sum(p.numel() for p in model.parameters())
        n_plain = n_plain or n_par
        n_attn  = sum(isinstance(m, AttentionBlock) for m in model.modules())
        n_xattn = sum(isinstance(m, CrossAttentionBlock) for m in model.modules())
        print(f"  parameters: {n_par:,} ({n_par - n_plain:+,} vs plain), "
              f"{n_attn} self-attn + {n_xattn} cross-attn blocks")

        # ---- 1. forward / backward at init ----
        model.train()
        with autocast_ctx():
            pred = model(x_t, t, c, drop_mask=drop_mask)
            loss = nn.MSELoss()(pred, noise)
        loss.backward()
        assert pred.shape == (B, IMG_SIZE, IMG_SIZE) and torch.isfinite(loss)
        assert abs(loss.item() - 1.0) < 0.1, f"loss {loss.item()} not ~1.0 at init"
        print(f"  [1] output={tuple(pred.shape)}, loss={loss.item():.5f} (~1.0 at init), "
              f"dropped {drop_mask.sum().item()}/{B}")

        # ---- 2. null independence ----
        _randomize_(model).eval()
        with torch.no_grad():
            dev_null = (model(x_t, t, c, drop_mask=drop_all)
                        - model(x_t, t, c_other, drop_mask=drop_all)).abs().max().item()
            dev_cond = (model(x_t, t, c)
                        - model(x_t, t, c_other)).abs().max().item()
        assert dev_null == 0.0, f"dropped rows still depend on c_norm ({dev_null:.3e})"
        assert dev_cond > 0.0, "conditioning has no effect even when not dropped"
        print(f"  [2] all dropped: max|out(c) - out(c')| = {dev_null:.3e} (must be 0); "
              f"none dropped: {dev_cond:.3e} (condition is live)")

        # ---- 3. periodicity ----
        with torch.no_grad():
            out       = model(x_t, t, c)
            out_shift = model(torch.roll(x_t, shifts, dims=(1, 2)), t, c)
            dev   = (out_shift - torch.roll(out, shifts, dims=(1, 2))).abs().max().item()
            scale = out.abs().max().item()
        if flags["circular_pad"]:
            assert dev < 1e-4, f"circular net not shift-equivariant ({dev:.3e})"
            verdict = "equivariant"
        else:
            verdict = "zero padding -> not equivariant, expected"
        print(f"  [3] shift {shifts}: max|f(roll x) - roll f(x)| = {dev:.3e} "
              f"(rel. to max|out|={scale:.2e}: {dev / scale:.2e}) -> {verdict}")

    # ---- 4. results_UNet/ checkpoint ----
    weights_dir = run_dirs("")[1]
    ckpt     = os.path.join(weights_dir, WEIGHTS_FINAL)
    cfg_path = os.path.join(weights_dir, CONFIG_FILE)
    print(f"\n[smoke-UNet] === results_UNet/ checkpoint: {ckpt} ===")
    if not os.path.exists(ckpt):
        print("  [4] skipped (no checkpoint)")
    elif not os.path.exists(cfg_path):
        print("  [4] skipped (no model_config.json: a pre-2026-10-11 zeros-null run)")
    else:
        model_kwargs, _ = split_model_config(load_model_config(cfg_path))
        null = model_kwargs.get("null_cond", "zeros")
        if null != "time_only":
            print(f"  [4] skipped (run trained with the removed null_cond={null!r})")
        else:
            model = EpsNet(**model_kwargs).to(DEVICE)
            model.load_state_dict(torch.load(ckpt, map_location=DEVICE), strict=True)
            flags = {k: model_kwargs[k] for k in ("circular_pad", "cross_attn")}
            print(f"  [4] loaded with strict=True using {CONFIG_FILE}: {flags}")

    # ---- 5. LR schedule + EMA ----
    print("\n[smoke-UNet] === LR schedule + EMA ===")
    epochs = range(1, EPOCHS + 1)
    off = [lr_at(e, lr_decay=False) for e in epochs]
    on  = [lr_at(e, lr_decay=True)  for e in epochs]
    n_hold = int(EPOCHS * (1.0 - LR_DECAY_FRAC))
    assert all(v == LR for v in off), "LR not constant with decay off"
    assert all(v == LR for v in on[:n_hold]), "LR changed before the decay start"
    assert all(a >= b for a, b in zip(on, on[1:])), "decayed LR not monotone"
    if LR_DECAY_FRAC > 0:
        assert on[-1] == LR_MIN and min(on) >= LR_MIN, "LR doesn't end exactly at LR_MIN"
    print(f"  [5] lr_at: off = {LR:.1e} every epoch; on = {LR:.1e} through epoch {n_hold}, "
          f"{on[(n_hold + EPOCHS) // 2 - 1]:.2e} at epoch {(n_hold + EPOCHS) // 2}, "
          f"{on[-1]:.1e} at epoch {EPOCHS}  (LR_DECAY={LR_DECAY} in this config)")

    torch.manual_seed(SEED)
    model     = EpsNet().to(DEVICE).train()
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    before    = {k: v.clone() for k, v in ema_model.state_dict().items()}
    opt = optim.Adam(model.parameters(), lr=LR)
    with autocast_ctx():
        loss = nn.MSELoss()(model(x_t, t, c, drop_mask=drop_mask), noise)
    opt.zero_grad(); loss.backward(); opt.step()
    ema_update_(ema_model, model, 0)
    d = min(EMA_DECAY, 1.0 / 10.0)
    msd = model.state_dict()
    dev   = max((v - (d * before[k] + (1 - d) * msd[k])).abs().max().item()
                for k, v in ema_model.state_dict().items())
    moved = max((v - before[k]).abs().max().item() for k, v in ema_model.state_dict().items())
    assert dev < 1e-6, f"EMA update off the formula ({dev:.3e})"
    assert moved > 0.0, "EMA weights didn't move after a step"
    EpsNet().to(DEVICE).load_state_dict(ema_model.state_dict(), strict=True)
    print(f"      EMA after one step (d={d}): max|ema - (d*old + (1-d)*model)| = {dev:.1e}, "
          f"moved {moved:.1e}; strict-loads into a fresh EpsNet")

    print("\n[smoke-UNet] PASSED")


if __name__ == "__main__":
    train()
