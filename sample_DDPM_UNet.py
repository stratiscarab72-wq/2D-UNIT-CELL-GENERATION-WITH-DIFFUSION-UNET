"""
Generate RVEs for a target stiffness with a trained UNet, then check them with FEM.

Saves samples, the denoising trajectory, the FEM validation and the loss curve
to <run>/img/. Run: python sample_DDPM_UNet.py
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # avoid OpenMP libiomp5md.dll clash (conda MKL + pip torch)
import numpy as np
import torch
import matplotlib.pyplot as plt

from train_DDPM_UNet import (
    EpsNet, make_diffusion_schedule, load_dataset,
    resolve_run_tag, run_dirs, load_model_config, split_model_config,
    DEVICE, TIMESTEPS, BETA_START, BETA_END, IMG_SIZE, DATA_PATH,
    WEIGHTS_FINAL, WEIGHTS_EMA_FINAL, STATS_FILE, CONFIG_FILE, LOSS_HIST_FILE, LOSS_PLOT_FILE,
)
from rve_homogenization import homogenize


# =============================================================================
# 0. Inference hyperparameters
# =============================================================================

RUN_TAG = resolve_run_tag()   # run to sample (same as the trainer); "" = results_UNet/
USE_EMA = True                # True: use the EMA weights

RESULTS_DIR, WEIGHTS_DIR, LOSSES_DIR = run_dirs(RUN_TAG)
IMG_DIR      = os.path.join(RESULTS_DIR, "img")
WEIGHTS_PATH = os.path.join(WEIGHTS_DIR, WEIGHTS_EMA_FINAL if USE_EMA else WEIGHTS_FINAL)
STATS_PATH   = os.path.join(WEIGHTS_DIR, STATS_FILE)
CONFIG_PATH  = os.path.join(WEIGHTS_DIR, CONFIG_FILE)
LOSSES_PATH  = os.path.join(LOSSES_DIR,  LOSS_HIST_FILE)

N_SAMPLES        = 16
TRAJECTORY_STEPS = 8
GUIDANCE_W       = 0   # CFG: eps = eps_cond + w * (eps_cond - eps_uncond); 0 = plain conditional
SEED             = 1234

EMA_SUFFIX   = "_ema" if USE_EMA else ""
WEIGHTS_DESC = "EMA weights" if USE_EMA else "raw weights"
SAMPLES_FILE = f"samples_UNet{EMA_SUFFIX}.png"
TRAJ_FILE    = f"diffusion_trajectory_UNet{EMA_SUFFIX}.png"
VALID_FILE   = f"c_hom_validation_UNet{EMA_SUFFIX}.png"

os.makedirs(IMG_DIR,    exist_ok=True)
os.makedirs(LOSSES_DIR, exist_ok=True)


# =============================================================================
# 1. Load model + stats
# =============================================================================

def load_model_and_stats(weights_path=WEIGHTS_PATH, stats_path=STATS_PATH,
                         config_path=CONFIG_PATH):
    if USE_EMA and not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"USE_EMA = True but {weights_path} doesn't exist: this run has no EMA "
            f"weights (trained with TRAIN_EMA = False or before EMA was added). Set USE_EMA = False "
            f"to sample its raw weights.")
    for p in (weights_path, stats_path):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Missing: {p}\nRun `python train_DDPM_UNet.py` first.")

    # rebuild the model from model_config.json
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"No {config_path}: runs without a model_config.json were trained with the "
            f"'zeros' CFG null, which was removed on 2026-10-24, so they can't be loaded.")
    cfg = load_model_config(config_path)
    null = cfg.get("null_cond", "zeros")
    if null != "time_only":
        raise ValueError(
            f"{config_path}: this run was trained with null_cond={null!r}; only 'time_only' "
            f"runs can be loaded (the 'zeros' / 'learned' modes were removed on 2026-10-24).")
    print(f"Loaded model config from {config_path}")
    for k, v in cfg.items():
        print(f"    {k:<24} = {v}")
    model_kwargs, schedule = split_model_config(cfg)
    current = {"timesteps": TIMESTEPS, "beta_start": BETA_START, "beta_end": BETA_END}
    for k, v in schedule.items():
        if v != current[k]:
            print(f"  WARNING: config {k}={v} but train_DDPM_UNet.{k.upper()}="
                  f"{current[k]}; sampling uses the module constant.")

    model = EpsNet(**model_kwargs).to(DEVICE)
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    model.eval()
    stats  = np.load(stats_path)
    c_mean = torch.from_numpy(stats["c_mean"]).float().to(DEVICE)
    c_std  = torch.from_numpy(stats["c_std"]).float().to(DEVICE)
    print(f"Loaded weights from {weights_path}")
    return model, c_mean, c_std


def c_props_to_norm(c_vec4, c_mean, c_std):
    """[C11, C12, C22, C33] -> normalized (1, 4) tensor."""
    c_raw = torch.from_numpy(np.asarray(c_vec4, dtype=np.float32)).unsqueeze(0).to(DEVICE)
    return (c_raw - c_mean) / c_std


# =============================================================================
# 2. CFG ancestral sampling
# =============================================================================

@torch.no_grad()
def sample(model, c_norm_target, n_samples=N_SAMPLES,
           collect_trajectory=False, seed=SEED, guidance_w=GUIDANCE_W):
    sched      = make_diffusion_schedule()
    betas      = sched["betas"]
    alphas     = sched["alphas"]
    sqrt_omacp = sched["sqrt_omacp"]

    g = torch.Generator(device=DEVICE).manual_seed(seed)
    x = torch.randn(n_samples, IMG_SIZE, IMG_SIZE, generator=g, device=DEVICE)

    cond_c   = c_norm_target.expand(n_samples, -1)
    drop_all = torch.ones(n_samples, dtype=torch.bool, device=DEVICE)   # unconditional pass

    if collect_trajectory:
        snap_idx  = np.linspace(TIMESTEPS - 1, 0, TRAJECTORY_STEPS, dtype=int)
        snapshots = {}

    for t in reversed(range(TIMESTEPS)):
        t_batch = torch.full((n_samples,), t, dtype=torch.long, device=DEVICE)

        eps_cond = model(x, t_batch, cond_c)
        if guidance_w == 0:
            eps_guided = eps_cond
        else:
            eps_uncond = model(x, t_batch, cond_c, drop_mask=drop_all)
            eps_guided = eps_cond + guidance_w * (eps_cond - eps_uncond)

        coef1   = 1.0 / torch.sqrt(alphas[t])
        coef2   = (1.0 - alphas[t]) / sqrt_omacp[t]
        z       = torch.randn(x.shape, generator=g, device=DEVICE) if t > 0 \
                  else torch.zeros_like(x)
        sigma_t = torch.sqrt(betas[t]) if t > 0 else 0.0

        x = coef1 * (x - coef2 * eps_guided) + sigma_t * z

        if collect_trajectory and t in snap_idx:
            snapshots[t] = x.detach().cpu().clone()

    return (x, snapshots) if collect_trajectory else x


# =============================================================================
# 3. FEM validation
# =============================================================================

def fem_validate(generated, c_hom_target):
    print("  Running FEM homogenization on generated samples...")
    idx_r  = [0, 0, 1, 2]; idx_c = [0, 1, 1, 2]   # pull [C11, C12, C22, C33] from a 3x3
    labels = ["C_11", "C_12", "C_22", "C_33"]
    target_vec = np.asarray(c_hom_target, dtype=float)

    gen_binary = (generated.cpu().numpy() >= 0.0).astype(float)   # binarize at 0
    c_actual   = []
    for i, rho in enumerate(gen_binary):
        C_act, _ = homogenize(rho, bc_type="periodic")
        c_actual.append(C_act[idx_r, idx_c])
        if (i + 1) % 4 == 0:
            print(f"    {i+1}/{len(gen_binary)} validated")
    c_actual = np.stack(c_actual)

    rel_err = np.abs(c_actual - target_vec) / (np.abs(target_vec) + 1e-12)
    print("\n  Per-component mean absolute relative error:")
    for j, lbl in enumerate(labels):
        print(f"    {lbl}: {rel_err[:,j].mean()*100:.2f}%  "
              f"(target={target_vec[j]:.4f}, mean_gen={c_actual[:,j].mean():.4f})")
    return c_actual, target_vec, labels, rel_err


# =============================================================================
# 4. Plotting
# =============================================================================

def plot_loss_curve():
    """Loss curves (linear + log scale, plus the CFG gap) -> losses/ and img/."""
    if not os.path.exists(LOSSES_PATH):
        print(f"  (skipped — {LOSSES_PATH} not found; train_DDPM_UNet.py "
              f"must finish at least once to produce this file)")
        return

    d = np.load(LOSSES_PATH)
    train, val = d["train"], d["val"]
    has_diag = "val_uncond" in d.files
    epochs = np.arange(1, len(train) + 1)

    final_train = train[-1]; final_val = val[-1]
    best_val_ep = int(np.argmin(val)) + 1
    best_val    = float(val.min())

    n_panels = 3 if has_diag else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 4.5))
    for ax, scale in zip(axes[:2], ("linear", "log")):
        ax.plot(epochs, train, label="Train loss")
        ax.plot(epochs, val,   label="Validation loss")
        if has_diag:
            ax.plot(epochs, d["val_uncond"], label="Validation loss (uncond)")
        if "val_ema" in d.files:
            ax.plot(epochs, d["val_ema"], label="Validation loss (EMA)")
        ax.set_yscale(scale)
        ax.set_xlabel("Epoch"); ax.set_ylabel("MSE loss")
        ax.set_title(f"{scale}-scale")
        ax.legend(); ax.grid(True, alpha=0.4)
        ax.axvline(best_val_ep, color="grey", linestyle=":", alpha=0.5)

    if has_diag:
        ax  = axes[2]
        gap = d["val_gap_t"]
        for k, lbl in enumerate(("t < T/3 (low noise)", "T/3 ≤ t < 2T/3",
                                 "t ≥ 2T/3 (high noise)")):
            ax.plot(epochs, gap[:, k], label=lbl)
        ax.axhline(0.0, color="grey", lw=0.8)
        ax.set_xlabel("Epoch"); ax.set_ylabel("val MSE uncond − cond")
        ax.set_title("CFG gap by timestep")
        ax.legend(); ax.grid(True, alpha=0.4)

    fig.suptitle(
        f"DDPM loss — UNet conditional (CFG)   "
        f"final train={final_train:.4f}  final val={final_val:.4f}   "
        f"best val={best_val:.4f} @ epoch {best_val_ep}",
        fontsize=10)
    plt.tight_layout()

    for out_dir in (LOSSES_DIR, IMG_DIR):
        out = os.path.join(out_dir, LOSS_PLOT_FILE)
        plt.savefig(out, dpi=120); print(f"  wrote {out}")
    plt.close()


def plot_samples(generated, c_hom_target):
    g_bin = (generated.cpu().numpy() >= 0.0).astype(np.float32)
    ncols = 4; nrows = int(np.ceil(g_bin.shape[0] / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2*ncols, 2*nrows+0.6))
    axes = np.atleast_1d(axes).flatten()
    for i, ax in enumerate(axes):
        ax.set_xticks([]); ax.set_yticks([])
        if i < g_bin.shape[0]:
            ax.imshow(g_bin[i].T, origin="lower", cmap="gray_r",
                      interpolation="nearest", vmin=0, vmax=1)
        else:
            ax.axis("off")
    fig.suptitle(f"Generated RVEs — UNet  (w={GUIDANCE_W}, {WEIGHTS_DESC})\n"
                 f"target [C11,C22,C33] ≈ [{c_hom_target[0]:.3f}, "
                 f"{c_hom_target[2]:.3f}, {c_hom_target[3]:.3f}]", fontsize=9)
    plt.tight_layout()
    out = os.path.join(IMG_DIR, SAMPLES_FILE)
    plt.savefig(out, dpi=120); plt.close(); print(f"  wrote {out}")


def plot_trajectory(snapshots, sample_idx=0):
    ts = sorted(snapshots.keys(), reverse=True)
    fig, axes = plt.subplots(1, len(ts), figsize=(2*len(ts), 2.4))
    for ax, t in zip(axes, ts):
        img = np.clip(snapshots[t][sample_idx].numpy(), -1, 1)
        ax.imshow(img.T, origin="lower", cmap="gray_r",
                  interpolation="nearest", vmin=-1, vmax=1)
        ax.set_title(f"t={t}", fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"Reverse diffusion trajectory — UNet (w={GUIDANCE_W}, {WEIGHTS_DESC})")
    plt.tight_layout()
    out = os.path.join(IMG_DIR, TRAJ_FILE)
    plt.savefig(out, dpi=120); plt.close(); print(f"  wrote {out}")


def plot_c_hom_validation(c_actual, target_vec, labels, rel_err):
    fig, axes = plt.subplots(2, 2, figsize=(8, 7.4))
    axes = axes.flatten()
    for j, (ax, lbl) in enumerate(zip(axes, labels)):
        ax.scatter(np.full(len(c_actual), target_vec[j]), c_actual[:, j],
                   alpha=0.7, s=40, color="seagreen", edgecolors="none")
        lo = min(target_vec[j], c_actual[:, j].min()) * 0.9
        hi = max(target_vec[j], c_actual[:, j].max()) * 1.1
        ax.plot([lo, hi], [lo, hi], "r--", lw=1, label="ideal y=x")
        ax.set_xlabel(f"target {lbl}"); ax.set_ylabel(f"FEM {lbl}")
        e = rel_err[:, j] * 100.0
        ax.set_title(f"{lbl}\nmean |rel. err| = {e.mean():.2f}%   "
                     f"(median {np.median(e):.2f}%, max {e.max():.2f}%)",
                     fontsize=9)
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
    fig.suptitle(f"FEM validation — UNet conditional  (w={GUIDANCE_W}, {WEIGHTS_DESC})   "
                 f"overall mean |rel. err| = {rel_err.mean()*100:.2f}%", fontsize=11)
    plt.tight_layout()
    out = os.path.join(IMG_DIR, VALID_FILE)
    plt.savefig(out, dpi=120); plt.close(); print(f"  wrote {out}")


# =============================================================================
# 5. Main
# =============================================================================

def main():
    print(f"Device: {DEVICE}")
    print(f"Run: RUN_TAG={RUN_TAG!r} -> {RESULTS_DIR}")

    print("\n[1/5] Plotting training loss curve...")
    plot_loss_curve()

    print("\n[2/5] Loading model and stats...")
    model, c_mean, c_std = load_model_and_stats()

    print("\n[3/5] Choosing conditioning target...")

    # Target [C11, C12, C22, C33]: "real", "manual", "isotropic" or "interp"
    TARGET_MODE = ("manual")

    if TARGET_MODE == "real":
        # label of one dataset sample
        d = np.load(DATA_PATH)
        SAMPLE_IDX = 3210
        if "properties_raw" in d:
            c_hom_target = d["properties_raw"][SAMPLE_IDX, :4].astype(np.float32)
        else:
            C = d["C_hom"][SAMPLE_IDX]
            c_hom_target = np.array([C[0, 0], C[0, 1], C[1, 1], C[2, 2]],
                                    dtype=np.float32)

    elif TARGET_MODE == "manual":
        # your own [C11, C12, C22, C33]
        c_hom_target = np.array([0.5, 0.2, 0.4, 0.12], dtype=np.float32)

    elif TARGET_MODE == "isotropic":
        # isotropic material from E and nu
        from rve_homogenization import plane_stress_D
        D = plane_stress_D(E=0.3, nu=0.3)
        c_hom_target = np.array([D[0, 0], D[0, 1], D[1, 1], D[2, 2]], dtype=np.float32)

    elif TARGET_MODE == "interp":
        # blend of two dataset samples
        d = np.load(DATA_PATH)
        A, B  = d["properties_raw"][0, :4], d["properties_raw"][1000, :4]
        alpha = 0.5                               # 0 = A, 1 = B
        c_hom_target = ((1 - alpha) * A + alpha * B).astype(np.float32)

    else:
        raise ValueError(f"unknown TARGET_MODE: {TARGET_MODE!r}")

    print(f"  TARGET_MODE = {TARGET_MODE}")
    print(f"  Target [C11, C12, C22, C33] = "
          f"[{c_hom_target[0]:.4f}, {c_hom_target[1]:.4f}, "
          f"{c_hom_target[2]:.4f}, {c_hom_target[3]:.4f}]")

    c_norm_target = c_props_to_norm(c_hom_target, c_mean, c_std)

    print(f"\n[4/5] Sampling {N_SAMPLES} RVEs with CFG (w={GUIDANCE_W})...")
    generated, snapshots = sample(model, c_norm_target,
                                  n_samples=N_SAMPLES, collect_trajectory=True)

    print("\n[5/5] Saving figures and running FEM validation...")
    plot_samples(generated, c_hom_target)
    plot_trajectory(snapshots)
    c_actual, target_vec, labels, rel_err = fem_validate(generated, c_hom_target)
    plot_c_hom_validation(c_actual, target_vec, labels, rel_err)

    print(f"\nDone. See `{IMG_DIR}` and `{LOSSES_DIR}`.")


if __name__ == "__main__":
    main()
