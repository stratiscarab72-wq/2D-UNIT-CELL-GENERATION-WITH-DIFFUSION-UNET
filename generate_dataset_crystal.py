"""
Generate periodic *crystal* RVE samples and their homogenized stiffness tensors.

A crystal cell is the super-level set of a cosine sum on a Bravais lattice
(`rve_crystal_trig`). Every cell is passed through a periodic-percolation gate
(`percolates_periodic`) BEFORE homogenization, so disconnected-island cells -- whose
solid does not form a load-bearing network -- are rejected. The FEM `homogenize`
routine is imported unchanged from `rve_homogenizationStratis`.

Output: data/rve_dataset_crystal.npz
  rho            : (M, 64, 64) float32  -- binary microstructure (crystal)
  C_hom          : (M, 3, 3)  float32  -- Voigt stiffness tensor
  volume_fraction: (M,)       float32  -- REALIZED solid fraction
  length_scale   : (M,)       float32
  lattice        : (M,)       <U6      -- 'square' or 'hex'  (NEW label)

M <= N: islanded cells are dropped, so the saved count can be below the requested N.
This script does NOT touch data/rve_dataset.npz or any other pipeline file.
"""

import os
import time
import multiprocessing as mp

import numpy as np
from scipy.ndimage import label   # default structuring element = 4-connectivity in 2D

from rve_homogenizationStratis import homogenize


# =============================================================================
# 1. Hyperparameters
# =============================================================================

N         = 100000                                   # requested samples (accepted <= N)
n         = 64                                      # grid resolution (IMG_SIZE)
OUT       = os.path.join("data", "rve_dataset_crystal.npz")
SEED      = 0
VF_RANGE  = (0.5, 0.7)    # percolating regime: crystal solid is a connected network here
LS_RANGE  = (0.05, 0.2)   # length scale as a FRACTION of L (matches rve_random_correlated)
JITTER    = 0.15          # phase noise for dataset variety
LATTICES  = ("square", "hex")
MAX_TRIES = 20            # reject-and-regenerate attempts per cell


# =============================================================================
# 2. Crystal generator  (same output contract as rve_random_correlated)
# =============================================================================

def rve_crystal_trig(volume_fraction, length_scale, lattice="square",
                     jitter=0.0, size=64, rng=None):
    """
    Periodic 'crystal' microstructure: the super-level set of a cosine sum on a
    Bravais lattice. Returns a uint8 (size, size) array in {0, 1}, exactly
    periodic on the grid, with solid fraction ~ volume_fraction.

    Parameters
    ----------
    volume_fraction : float in (0, 1)     target solid fraction (phase value == 1)
    length_scale    : float               feature/period size as a FRACTION of L
                                           (same meaning as in rve_random_correlated;
                                           the pipeline draws ~0.05-0.2)
    lattice         : {'square', 'hex'}    p4mm or p6mm symmetry
    jitter          : float >= 0           small phase noise for dataset variety
    size            : int                  grid resolution (match the pipeline)
    rng             : np.random.Generator or None
    """
    rng = np.random.default_rng() if rng is None else rng

    # length_scale is a fraction of L, so the number of periods across the cell is
    # ~1/length_scale. Integer period count => the field is EXACTLY periodic on the
    # size-grid (required by the periodic-BC homogenizer; no seam). Clamp so the
    # smallest feature stays >= ~6 px for the Q4 mesh to resolve it.
    n_per = int(np.clip(round(1.0 / max(length_scale, 1.0 / size)), 1, size // 6))

    x = np.arange(size) / size
    X, Y = np.meshgrid(x, x, indexing="ij")
    k = 2.0 * np.pi * n_per

    if lattice == "square":                        # wallpaper group p4mm
        phi = np.cos(k * X) + np.cos(k * Y)
    elif lattice == "hex":                          # p6mm: three waves at 60 deg
        phi = (np.cos(k * X)
               + np.cos(k * (0.5 * X + np.sqrt(3) / 2.0 * Y))
               + np.cos(k * (0.5 * X - np.sqrt(3) / 2.0 * Y)))
    else:
        raise ValueError("lattice must be 'square' or 'hex'")

    if jitter:                                      # phase noise -> dataset variety
        px, py = rng.uniform(0.0, 2.0 * np.pi, size=2)
        phi = phi + jitter * (np.cos(k * X + px) + np.cos(k * Y + py))

    c = np.quantile(phi, 1.0 - volume_fraction)     # level set -> exact volume fraction
    return (phi >= c).astype(np.uint8)


# =============================================================================
# 3. Periodic-connectivity gate  ("kill cells with islands")
# =============================================================================

def percolates_periodic(rho):
    """True iff the solid phase connects to its own periodic images in BOTH x and y
    (i.e. the tiled medium is load-bearing). 4-connectivity (diagonal-only contact is
    an FE hinge in Q4 elements and transfers no load); periodicity is handled by a
    3x3 tiling so wrap-around connections become explicit."""
    H, W = rho.shape
    lbl, _ = label(np.tile(rho, (3, 3)))
    c = lbl[H:2 * H, W:2 * W]                                # labels in the central cell
    left, right = lbl[H:2 * H, 0:W], lbl[H:2 * H, 2 * W:3 * W]
    up,   down  = lbl[0:H, W:2 * W], lbl[2 * H:3 * H, W:2 * W]
    x_perc = np.any((c > 0) & ((c == left) | (c == right)))  # same label one period over
    y_perc = np.any((c > 0) & ((c == up)   | (c == down)))
    return bool(x_perc and y_perc)


def sample_valid(generator, volume_fraction, length_scale, rng,
                 max_tries=20, **kwargs):
    """Reject-and-regenerate wrapper: returns the first generated cell that percolates
    in both directions, or None if none is found within max_tries. Keeps the generated
    morphology exact (no material is deleted), so the requested volume fraction stays
    valid. Pass generator-specific options via kwargs (e.g. lattice='hex')."""
    for _ in range(max_tries):
        rho = generator(volume_fraction, length_scale, rng=rng, **kwargs)
        if percolates_periodic(rho):
            return rho
    return None


# =============================================================================
# 4. Per-sample worker
# =============================================================================

def _generate_one(args):
    idx, vf, ls, lattice, seed_seq = args
    rng = np.random.default_rng(seed_seq)
    rho = sample_valid(rve_crystal_trig, vf, ls, rng,
                       lattice=lattice, jitter=JITTER, size=n, max_tries=MAX_TRIES)
    if rho is None:
        return None                                  # connectivity not satisfied -> skip
    C_hom, _ = homogenize(rho, bc_type='periodic')   # 3x3 Voigt stiffness
    return (idx, rho.astype(np.float32), C_hom.astype(np.float32),
            float(rho.mean()),                        # store the REALIZED fraction
            float(ls), lattice)


# =============================================================================
# 5. Main: build the crystal-only dataset
# =============================================================================

if __name__ == "__main__":
    # Independent random streams: one for parameter draws, one per worker (so jitter
    # phases are reproducible and decoupled from the parameter sampling).
    param_ss, *worker_ss = np.random.SeedSequence(SEED).spawn(N + 1)
    master = np.random.default_rng(param_ss)

    vfs  = master.uniform(*VF_RANGE, size=N)
    lss  = master.uniform(*LS_RANGE, size=N)
    lats = master.choice(LATTICES, size=N)
    args = [(i, float(vfs[i]), float(lss[i]), str(lats[i]), worker_ss[i])
            for i in range(N)]

    n_workers = max(1, mp.cpu_count() // 2)
    print(f"Generating up to {N} CRYSTAL samples at {n}x{n} using {n_workers} workers "
          f"(islanded cells are rejected)...")
    t0 = time.time()

    results = []
    rejected = 0
    with mp.Pool(n_workers) as pool:
        for done, res in enumerate(pool.imap_unordered(_generate_one, args), start=1):
            if res is None:
                rejected += 1
            else:
                results.append(res)
            if done % 500 == 0:
                elapsed = time.time() - t0
                eta = elapsed / done * (N - done)
                print(f"  {done:5d}/{N}  accepted {len(results):5d}  rejected {rejected:4d}"
                      f"  elapsed {elapsed:.0f}s  eta {eta:.0f}s")

    results.sort(key=lambda r: r[0])                 # deterministic output order
    M = len(results)
    if M == 0:
        raise RuntimeError("No percolating crystal cells were generated -- check VF_RANGE.")

    rhos    = np.stack([r[1] for r in results])                       # (M, n, n) f32
    C_homs  = np.stack([r[2] for r in results])                       # (M, 3, 3) f32
    vf_log  = np.array([r[3] for r in results], dtype=np.float32)     # (M,)
    ls_log  = np.array([r[4] for r in results], dtype=np.float32)     # (M,)
    lat_log = np.array([r[5] for r in results])                       # (M,) <U6

    np.savez_compressed(OUT, rho=rhos, C_hom=C_homs,
                        volume_fraction=vf_log, length_scale=ls_log,
                        lattice=lat_log)
    print(f"\nAccepted {M}/{N} cells ({rejected} rejected as islands).")
    print(f"Saved to {OUT}  ({os.path.getsize(OUT) / 1e6:.1f} MB)")
