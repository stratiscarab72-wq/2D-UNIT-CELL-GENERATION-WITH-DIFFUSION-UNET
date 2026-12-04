"""
Parity test: target vs. generated stiffness for a trained model.

Copy a run's weights/ folder into parity/. The script draws N_TARGETS targets
not used in training, generates N_PER_TARGET structures for each, runs FEM on
all of them and plots target vs. FEM stiffness with R².

Outputs in parity/: parity_<model>.png (plot), .npz (all data), .json (settings
and R² / errors). Run: python sample_DDPM_UNet_parity.py
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # avoid OpenMP libiomp5md.dll clash (conda MKL + pip torch)
import re
import json
import time
import datetime
import importlib.util
import multiprocessing as mp
import numpy as np

from rve_homogenization import homogenize

# torch is imported inside functions so the FEM worker processes stay light


# =============================================================================
# 0. Hyperparameters
# =============================================================================

HERE = os.path.dirname(os.path.abspath(__file__))

PARITY_DIR   = os.path.join(HERE, "parity")   # weights folder goes here; outputs too
WEIGHTS_DIR  = None      # None: find it inside PARITY_DIR
MODEL_SCRIPT = None      # None: pick the trainer from the weights file name
USE_EMA      = True      # use the EMA weights
EPOCH        = None      # None: final weights; N: the epoch-N checkpoint
GUIDANCE_W   = 2         # CFG: eps = eps_cond + w * (eps_cond - eps_uncond); 0 = plain conditional
DATA_PATH    = None      # None: the dataset recorded in model_config.json

N_TARGETS    = 1000      # number of targets
N_PER_TARGET = 4         # structures per target
BATCH        = 128       # sampling batch size
TARGET_SEED  = 0
SEED         = 1234
TARGET_POOL  = "unseen"  # "unseen": skip the training samples; "all": whole dataset
N_WORKERS    = max(1, mp.cpu_count() // 2)   # FEM processes
PLOT_ONLY    = False     # True: only re-plot from the saved npz

CONFIG_FILE = "model_config.json"
STATS_FILE  = "c_hom_stats.npz"
LABELS      = ["C11", "C12", "C22", "C33"]
SCHEDULE_KEYS = ("timesteps", "beta_start", "beta_end")
TRAINING_KEY  = "training"
MODEL_SCRIPTS = {                       # weights name -> trainer
    "UNet":         "train_DDPM_UNet.py",
    "ResBlock":     "train_DDPM_ResBlock.py",
    "ResBlockFLAT": "trainResblockFLAT.py",
}


# =============================================================================
# 1. Weights folder
# =============================================================================

def find_weights_dir():
    """WEIGHTS_DIR, or the single folder under PARITY_DIR with a c_hom_stats.npz."""
    if WEIGHTS_DIR is not None:
        return WEIGHTS_DIR
    hits = sorted(root for root, _, files in os.walk(PARITY_DIR) if STATS_FILE in files)
    if not hits:
        raise FileNotFoundError(
            f"No weights folder in {PARITY_DIR}. Paste a run's weights/ folder there "
            f"({CONFIG_FILE}, {STATS_FILE}, eps_net_*_final.pth).")
    if len(hits) > 1:
        raise RuntimeError(
            f"{len(hits)} weights folders in {PARITY_DIR}:\n  " + "\n  ".join(hits) +
            "\nKeep one, or point WEIGHTS_DIR at the one to use.")
    return hits[0]


def find_weights_file(weights_dir):
    """The eps_net_*.pth that USE_EMA / EPOCH select -> (file name, model name)."""
    which  = "final" if EPOCH is None else f"epoch_{EPOCH}"
    files  = sorted(os.listdir(weights_dir))
    suffix = f"_ema_{which}.pth" if USE_EMA else f"_{which}.pth"
    hits   = [f for f in files if f.startswith("eps_net_") and f.endswith(suffix)
              and (USE_EMA or not f.endswith(f"_ema_{which}.pth"))]
    if len(hits) != 1:
        pths = [f for f in files if f.endswith(".pth")]
        hint = ""
        if USE_EMA and not any("_ema_" in f for f in pths):
            hint = ("\nThis run has no EMA weights (trained with TRAIN_EMA = False or "
                    "before EMA existed). Set USE_EMA = False.")
        raise FileNotFoundError(
            f"Expected one eps_net_*{suffix} in {weights_dir}, found {hits or 'none'}.{hint}"
            f"\n.pth files there: {pths}")
    name = re.fullmatch(r"eps_net_(.+?)(_ema)?_(final|epoch_\d+)\.pth", hits[0]).group(1)
    return hits[0], name


def load_config(weights_dir):
    """model_config.json -> (raw dict, EpsNet kwargs, schedule, training record or None)."""
    path = os.path.join(weights_dir, CONFIG_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Runs trained before model_config.json existed can't "
            f"be rebuilt from their weights folder alone.")
    with open(path) as f:
        raw = json.load(f)
    kwargs = {k: tuple(v) if isinstance(v, list) else v
              for k, v in raw.items()
              if k not in SCHEDULE_KEYS and k != TRAINING_KEY}
    kwargs.setdefault("null_cond", "zeros")
    schedule = {k: raw[k] for k in SCHEDULE_KEYS}
    return raw, kwargs, schedule, raw.get(TRAINING_KEY)


def resolve_model_script(model_name):
    """MODEL_SCRIPT, or (None) the trainer that writes eps_net_<model_name>_* weights."""
    if MODEL_SCRIPT is not None:
        return MODEL_SCRIPT
    if model_name not in MODEL_SCRIPTS:
        raise ValueError(
            f"No trainer known for eps_net_{model_name}_* weights (known: "
            f"{', '.join(MODEL_SCRIPTS)}). Set MODEL_SCRIPT to the trainer of that run.")
    return MODEL_SCRIPTS[model_name]


def import_model_script(model_script):
    """Import a trainer file to get its EpsNet."""
    path = model_script if os.path.isabs(model_script) else os.path.join(HERE, model_script)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model script {path} not found.")
    spec   = importlib.util.spec_from_file_location(
        os.path.splitext(os.path.basename(path))[0], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_model(weights_dir, weights_file, kwargs, device, model_script):
    import torch
    module = import_model_script(model_script)
    hint = (f"Do the weights in {weights_dir} come from {model_script}? "
            f"Set MODEL_SCRIPT to the trainer of that run.")
    try:
        model = module.EpsNet(**kwargs).to(device)
    except TypeError as e:
        raise TypeError(f"{CONFIG_FILE} doesn't fit {model_script}'s EpsNet: {e}\n{hint}") from None
    state = torch.load(os.path.join(weights_dir, weights_file), map_location=device)
    try:
        model.load_state_dict(state)                      # strict
    except RuntimeError as e:
        raise RuntimeError(f"{weights_file} doesn't load into {model_script}'s EpsNet.\n"
                           f"{hint}\n{e}") from None
    return model.eval()


# =============================================================================
# 2. Targets
# =============================================================================

def _abs_path(path):
    """Absolute path; relative paths start at HERE."""
    path = path.replace("\\", "/")
    return os.path.normpath(path if os.path.isabs(path) else os.path.join(HERE, path))


def resolve_data_path(training):
    """DATA_PATH, else the training record's data_path."""
    if DATA_PATH is None:
        if training is None:
            raise ValueError(f"{CONFIG_FILE} has no training record (runs before "
                             f"2026-10-11): set DATA_PATH, and TARGET_POOL = 'all'.")
        path = _abs_path(training["data_path"])
    else:
        path = _abs_path(DATA_PATH)
        if training is not None and path != _abs_path(training["data_path"]):
            print(f"  WARNING: DATA_PATH={DATA_PATH} but the run trained on "
                  f"{training['data_path']}.")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset {path} not found.")
    return path


def load_labels(path):
    """Dataset labels as (N, 4) [C11, C12, C22, C33]."""
    d = np.load(path)
    if "properties_raw" in d:
        return d["properties_raw"][:, :4].astype(np.float32)
    C = d["C_hom"]
    return C[:, [0, 0, 1, 2], [0, 1, 1, 2]].astype(np.float32)


def training_subset(avail, n_use, data_seed):
    """Indices used in training (train + val), same as the trainer."""
    import torch
    if data_seed is None:
        return np.arange(n_use)
    gen = torch.Generator().manual_seed(data_seed)
    return torch.randperm(avail, generator=gen)[:n_use].numpy()


def pick_targets(path, training):
    labels = load_labels(path)
    pool   = np.arange(len(labels))
    if TARGET_POOL == "unseen":
        if training is None:
            raise ValueError(f"TARGET_POOL = 'unseen' needs the training record in "
                             f"{CONFIG_FILE} (n_use, data_seed); this run has none. "
                             f"Use TARGET_POOL = 'all'.")
        if training.get("mix_datasets"):
            print("  WARNING: the run mixed datasets, can't rebuild its training subset; "
                  "drawing from the whole file.")
        else:
            pool = np.setdiff1d(pool, training_subset(len(labels), training["n_use"],
                                                      training["data_seed"]))
            print(f"  Excluding the training subset (n_use={training['n_use']}, "
                  f"data_seed={training['data_seed']})")
    elif TARGET_POOL != "all":
        raise ValueError(f"unknown TARGET_POOL: {TARGET_POOL!r}")
    rng = np.random.default_rng(TARGET_SEED)
    idx = np.sort(rng.choice(pool, size=N_TARGETS, replace=False))
    print(f"  {N_TARGETS} targets from a pool of {len(pool)} / {len(labels)} rows of {path}")
    return idx, labels[idx], len(pool)


# =============================================================================
# 3. CFG ancestral sampling
# =============================================================================

def sample(model, c_norm, schedule, img_size, seed, guidance_w, device):
    """Generate len(c_norm) structures in [-1, 1], one per conditioning row."""
    import torch
    T          = schedule["timesteps"]
    betas      = torch.linspace(schedule["beta_start"], schedule["beta_end"], T, device=device)
    alphas     = 1.0 - betas
    sqrt_omacp = torch.sqrt(1.0 - torch.cumprod(alphas, dim=0))

    n        = len(c_norm)
    g        = torch.Generator(device=device).manual_seed(seed)
    x        = torch.randn(n, img_size, img_size, generator=g, device=device)
    drop_all = torch.ones(n, dtype=torch.bool, device=device)        # unconditional pass
    with torch.no_grad():
        for t in reversed(range(T)):
            t_batch = torch.full((n,), t, dtype=torch.long, device=device)
            eps = model(x, t_batch, c_norm)
            if guidance_w != 0:
                eps_uncond = model(x, t_batch, c_norm, drop_mask=drop_all)
                eps = eps + guidance_w * (eps - eps_uncond)
            coef1   = 1.0 / torch.sqrt(alphas[t])
            coef2   = (1.0 - alphas[t]) / sqrt_omacp[t]
            z       = torch.randn(x.shape, generator=g, device=device) if t > 0 \
                      else torch.zeros_like(x)
            sigma_t = torch.sqrt(betas[t]) if t > 0 else 0.0
            x = coef1 * (x - coef2 * eps) + sigma_t * z
    return x


# =============================================================================
# 4. FEM worker
# =============================================================================

def _fem_one(rho):
    C, _ = homogenize(rho.astype(float), bc_type="periodic")
    return C[[0, 0, 1, 2], [0, 1, 1, 2]]


# =============================================================================
# 5. Statistics + plot
# =============================================================================

def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1.0 - ss_res / ss_tot


def parity_stats(c_target, c_gen):
    """Per component: R², mean and median |relative error| in %."""
    rel = np.abs(c_gen - c_target) / (np.abs(c_target) + 1e-12) * 100.0
    out = {lbl: {"r2": float(r2_score(c_target[:, j], c_gen[:, j])),
                 "mean_rel_err_pct": float(rel[:, j].mean()),
                 "median_rel_err_pct": float(np.median(rel[:, j]))}
           for j, lbl in enumerate(LABELS)}
    out["overall_mean_rel_err_pct"] = float(rel.mean())
    return out


def plot_parity(c_target, c_gen, out_png, title):
    import matplotlib.pyplot as plt
    stats = parity_stats(c_target, c_gen)
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.2))
    print("\n  Component   R²        mean |rel err|   median |rel err|")
    for j, (ax, lbl) in enumerate(zip(axes, LABELS)):
        x, y, s = c_target[:, j], c_gen[:, j], stats[lbl]
        print(f"  {lbl:<10}  {s['r2']:.4f}    {s['mean_rel_err_pct']:7.2f}%         "
              f"{s['median_rel_err_pct']:7.2f}%")

        ax.scatter(x, y, s=12, alpha=0.15, color="tab:blue", edgecolors="none")
        lo = min(x.min(), y.min()); hi = max(x.max(), y.max())
        pad = 0.03 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="tab:red", lw=1)
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal")
        ax.text(0.05, 0.93, f"R$^2$ = {s['r2']:.4f}", transform=ax.transAxes, fontsize=12)
        ax.set_xlabel(f"Target {lbl}", fontsize=12)
        ax.set_ylabel(f"Generated {lbl}", fontsize=12)
        ax.grid(True, alpha=0.4)
    print(f"  overall mean |rel err| = {stats['overall_mean_rel_err_pct']:.2f}%")
    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150, bbox_inches="tight"); plt.close()
    print(f"\n  wrote {out_png}")
    return stats


def make_title(model_name, n_params, weights_file, training):
    weights = "EMA weights" if USE_EMA else "raw weights"
    line1 = (f"Parity — {model_name} {n_params / 1e6:.2f}M ({weights}, {weights_file})  "
             f"w={GUIDANCE_W}  {N_TARGETS} targets × {N_PER_TARGET} structures "
             f"(pool: {TARGET_POOL})")
    if training is None:
        return line1 + "\nno training record in model_config.json"
    return (line1 + f"\ntrained on {os.path.basename(_abs_path(training['data_path']))}, "
            f"n_use={training['n_use']}, data_seed={training['data_seed']}, "
            f"{training['epochs']} epochs" + (", LR decay" if training.get("lr_decay") else ""))


# =============================================================================
# 6. Main
# =============================================================================

def main():
    os.makedirs(PARITY_DIR, exist_ok=True)
    weights_dir = find_weights_dir()
    weights_file, model_name = find_weights_file(weights_dir)

    tag  = ("_ema" if USE_EMA else "") + ("" if EPOCH is None else f"_epoch{EPOCH}")
    stem = os.path.join(PARITY_DIR, f"parity_{model_name}{tag}")
    out_png, out_npz, out_json = stem + ".png", stem + ".npz", stem + ".json"

    if PLOT_ONLY:
        d = np.load(out_npz)
        plot_parity(d["c_target"], d["c_gen"], out_png, str(d["title"]))
        return

    import torch
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_script = resolve_model_script(model_name)
    print(f"\n[1/4] Loading {weights_file} from {weights_dir} into {model_script}'s EpsNet...")
    raw_cfg, kwargs, schedule, training = load_config(weights_dir)
    for k, v in kwargs.items():
        print(f"    {k:<24} = {v}")
    model    = load_model(weights_dir, weights_file, kwargs, device, model_script)
    n_params = sum(p.numel() for p in model.parameters())
    stats    = np.load(os.path.join(weights_dir, STATS_FILE))
    c_mean   = torch.from_numpy(stats["c_mean"]).float().to(device)
    c_std    = torch.from_numpy(stats["c_std"]).float().to(device)
    print(f"  {model_name}: {n_params:,} parameters, "
          f"{'EMA' if USE_EMA else 'raw'} weights, T={schedule['timesteps']}, device {device}")

    print("\n[2/4] Picking targets...")
    data_path = resolve_data_path(training)
    target_idx, targets, pool_size = pick_targets(data_path, training)
    c_target = np.repeat(targets, N_PER_TARGET, axis=0)
    n_total  = len(c_target)

    img_size = kwargs["img_size"]
    print(f"\n[3/4] Generating {n_total} structures on {device} "
          f"(T={schedule['timesteps']}, w={GUIDANCE_W}, batch {BATCH})...")
    c_norm  = (torch.from_numpy(c_target).to(device) - c_mean) / c_std
    rho_gen = np.empty((n_total, img_size, img_size), dtype=np.uint8)
    t0 = time.time()
    for b, start in enumerate(range(0, n_total, BATCH)):
        cb = c_norm[start:start + BATCH]
        x  = sample(model, cb, schedule, img_size, SEED + b, GUIDANCE_W, device)
        rho_gen[start:start + len(cb)] = (x >= 0.0).cpu().numpy()
        done = start + len(cb); el = time.time() - t0
        print(f"    {done}/{n_total}  elapsed {el:.0f}s  eta {el / done * (n_total - done):.0f}s")
    t_sample = time.time() - t0
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    del model; torch.cuda.empty_cache()

    print(f"\n[4/4] FEM-homogenizing {n_total} structures with {N_WORKERS} workers...")
    c_gen = np.empty((n_total, 4), dtype=np.float32)
    t0 = time.time()
    with mp.Pool(N_WORKERS) as pool:
        for i, c in enumerate(pool.imap(_fem_one, rho_gen, chunksize=8)):
            c_gen[i] = c
            if (i + 1) % 250 == 0 or i + 1 == n_total:
                el = time.time() - t0
                print(f"    {i+1}/{n_total}  elapsed {el:.0f}s  eta {el / (i+1) * (n_total - i - 1):.0f}s")
    t_fem = time.time() - t0

    title = make_title(model_name, n_params, weights_file, training)
    np.savez_compressed(out_npz, target_idx=target_idx, c_target=c_target, c_gen=c_gen,
                        rho_gen=rho_gen, guidance_w=GUIDANCE_W, title=title,
                        model_script=model_script, weights_file=weights_file,
                        n_targets=N_TARGETS, n_per_target=N_PER_TARGET,
                        target_pool=TARGET_POOL, data_path=data_path, use_ema=USE_EMA)
    print(f"  wrote {out_npz}")

    results = plot_parity(c_target, c_gen, out_png, title)

    weights_path = os.path.join(weights_dir, weights_file)
    report = {
        "created":       datetime.datetime.now().isoformat(timespec="seconds"),
        "model_script":  model_script,
        "model_name":    model_name,
        "n_params":      n_params,
        "weights_dir":   os.path.relpath(weights_dir, PARITY_DIR),
        "weights_file":  weights_file,
        "weights_file_modified": datetime.datetime.fromtimestamp(
            os.path.getmtime(weights_path)).isoformat(timespec="seconds"),
        "use_ema":       USE_EMA,
        "epoch":         "final" if EPOCH is None else EPOCH,
        "model_config":  raw_cfg,
        "c_hom_stats":   {"c_mean": stats["c_mean"].tolist(), "c_std": stats["c_std"].tolist()},
        "parity": {
            "guidance_w": GUIDANCE_W, "n_targets": N_TARGETS, "n_per_target": N_PER_TARGET,
            "target_pool": TARGET_POOL, "pool_size": int(pool_size),
            "target_seed": TARGET_SEED, "seed": SEED, "batch": BATCH,
            "data_path": training["data_path"] if DATA_PATH is None else DATA_PATH,
            "device": gpu_name,
            "sampling_s": round(t_sample, 1), "fem_s": round(t_fem, 1),
        },
        "results": results,
        "outputs": [os.path.basename(out_png), os.path.basename(out_npz)],
    }
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  wrote {out_json}")


if __name__ == "__main__":
    main()
