"""
Generate random RVE samples and their homogenized stiffness tensors.
Output: data/rve_dataset.npz
  rho            : (N, 64, 64) float32  — binary microstructure
  C_hom          : (N, 3, 3)  float32  — Voigt stiffness tensor
  volume_fraction: (N,)       float32
  length_scale   : (N,)       float32
"""

import os
import time
import multiprocessing as mp
import numpy as np
from rve_homogenizationStratis import rve_random_correlated, homogenize

N = 10000
n = 64
OUT = os.path.join("data", "rve_dataset.npz")
SEED = 0


def _generate_one(args):
    idx, vf, ls = args
    rho = rve_random_correlated(n, volume_fraction=vf, length_scale=ls)
    C_hom, _ = homogenize(rho, bc_type='periodic')
    return idx, rho.astype(np.float32), C_hom.astype(np.float32), float(vf), float(ls)


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    vfs = rng.uniform(0.3, 0.7, size=N)
    lss = rng.uniform(0.05, 0.2, size=N)
    args = [(i, float(vfs[i]), float(lss[i])) for i in range(N)]

    rhos   = np.empty((N, n, n), dtype=np.float32)
    C_homs = np.empty((N, 3, 3), dtype=np.float32)
    vf_log = np.empty(N, dtype=np.float32)
    ls_log = np.empty(N, dtype=np.float32)

    n_workers = max(1, mp.cpu_count() // 2)
    print(f"Generating {N} samples at {n}x{n} using {n_workers} workers...")
    t0 = time.time()

    with mp.Pool(n_workers) as pool:
        for done, (idx, rho, C_hom, vf, ls) in enumerate(
                pool.imap_unordered(_generate_one, args), start=1):
            rhos[idx]   = rho
            C_homs[idx] = C_hom
            vf_log[idx] = vf
            ls_log[idx] = ls
            if done % 500 == 0:
                elapsed = time.time() - t0
                eta = elapsed / done * (N - done)
                print(f"  {done:5d}/{N}  elapsed {elapsed:.0f}s  eta {eta:.0f}s")

    np.savez_compressed(OUT, rho=rhos, C_hom=C_homs,
                        volume_fraction=vf_log, length_scale=ls_log)
    print(f"\nSaved {N} samples to {OUT}  ({os.path.getsize(OUT) / 1e6:.1f} MB)")
