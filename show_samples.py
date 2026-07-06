"""
Show 20 random microstructure samples from a chosen .npz dataset.
========================================================================

Run this file and it saves a PNG grid of random RVE samples into THIS folder
(and pops the figure up if a display is available).

Choosing which dataset:
  1. command-line arg   ->  python data/show_samples.py rve_dataset_crystal.npz
  2. the DATASET constant below (set it to a filename to skip the prompt)
  3. otherwise an interactive menu lists every *.npz in this folder.

Works with any dataset that stores an (N, H, W) microstructure array (the
pipeline's `rho` key). If `volume_fraction`, `lattice`, or `C_hom` are present
they are shown in each panel's title.
"""

import os
import sys
import glob

import numpy as np
import matplotlib.pyplot as plt


# =============================================================================
#  >>> CHOOSE THE DATASET HERE <<<
#  Set DATASET to the .npz filename (in this same `data` folder) you want to
#  pull samples from. Examples:
#       "rve_dataset.npz"          -> random correlated-noise RVEs
#       "rve_dataset_crystal.npz"  -> crystal-lattice RVEs (once generated)
#       "rve_dataset_gpu.npz"      -> GPU-generated random RVEs
#  Set DATASET = None instead to get an interactive menu of every *.npz here.
#  (A command-line filename, if given, always overrides this.)
# =============================================================================
DATASET = "rve_dataset_crystal.npz"

# ---- other knobs (edit in place; project convention = module-level constants) ----
N_SAMPLES = 20              # how many random samples to display
GRID      = (4, 5)         # (rows, cols); rows*cols should be >= N_SAMPLES
SEED      = None            # int for reproducible picks; None = fresh random each run
RHO_KEYS  = ("rho", "microstructure", "images", "x")   # candidate image-array keys

DATA_DIR = os.path.dirname(os.path.abspath(__file__))   # this script's folder


def choose_dataset():
    """Resolve which .npz to load: CLI arg > DATASET constant > interactive menu."""
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        return arg if os.path.isabs(arg) else os.path.join(DATA_DIR, arg)
    if DATASET:
        return os.path.join(DATA_DIR, DATASET)

    npzs = sorted(glob.glob(os.path.join(DATA_DIR, "*.npz")))
    if not npzs:
        sys.exit(f"No .npz files found in {DATA_DIR}")
    print("Available datasets:")
    for i, p in enumerate(npzs):
        print(f"  [{i}] {os.path.basename(p)}  ({os.path.getsize(p) / 1e6:.1f} MB)")
    while True:
        choice = input(f"Choose a dataset [0-{len(npzs) - 1}]: ").strip()
        if choice.isdigit() and 0 <= int(choice) < len(npzs):
            return npzs[int(choice)]
        print("  invalid choice, try again.")


def find_rho(d):
    """Return (key, array) for the (N, H, W) microstructure field in the npz."""
    for k in RHO_KEYS:
        if k in d.files and d[k].ndim == 3:
            return k, d[k]
    for k in d.files:                       # fallback: first 3-D array
        if d[k].ndim == 3:
            return k, d[k]
    sys.exit(f"No (N, H, W) image array found; available keys = {d.files}")


def main():
    path = choose_dataset()
    if not os.path.exists(path):
        sys.exit(f"Dataset not found: {path}")
    name = os.path.splitext(os.path.basename(path))[0]

    print(f"Loading {path} ...")
    d = np.load(path, allow_pickle=False)
    rho_key, rho = find_rho(d)
    M = rho.shape[0]
    print(f"  '{rho_key}': {M} samples of shape {rho.shape[1:]}")

    rng = np.random.default_rng(SEED)
    rows, cols = GRID
    k = min(N_SAMPLES, rows * cols, M)
    idx = np.sort(rng.choice(M, size=k, replace=False))
    samples = rho[idx].astype(np.float32)

    # Optional per-sample metadata (only used if the dataset carries it).
    vf = (d["volume_fraction"][idx] if "volume_fraction" in d.files
          else samples.reshape(k, -1).mean(axis=1))
    lattice = d["lattice"][idx] if "lattice" in d.files else None
    chom = d["C_hom"][idx] if "C_hom" in d.files else None

    vmin, vmax = float(samples.min()), float(samples.max())   # general (binary -> 0,1)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.0, rows * 2.4),
                             layout="constrained")
    axes = np.atleast_1d(axes).ravel()
    for a in range(rows * cols):
        ax = axes[a]
        ax.axis("off")
        if a >= k:
            continue
        # rho.T + origin='lower' matches plot_rve in rve_homogenizationStratis.
        ax.imshow(samples[a].T, origin="lower", cmap="gray_r",
                  interpolation="nearest", vmin=vmin, vmax=vmax)
        title = f"#{idx[a]}  vf={float(vf[a]):.2f}"
        if lattice is not None:
            title += f"  {str(lattice[a])}"
        if chom is not None:
            title += f"\nC11={chom[a, 0, 0]:.2f}"
        ax.set_title(title, fontsize=7)

    fig.suptitle(f"{name}:  {k} random samples (of {M})", fontsize=12)

    out = os.path.join(DATA_DIR, f"{name}_samples.png")
    fig.savefig(out, dpi=130)
    print(f"Saved {out}")
    plt.show()


if __name__ == "__main__":
    main()
