# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

Prototype for inverse materials design: a conditional DDPM (denoising diffusion model) that generates 2D binary RVE microstructures (64×64) conditioned on a target homogenized stiffness tensor `C_hom`. A finite-element homogenization solver provides both the training labels and the validation of generated samples. Two parallel model families exist — a **flat ResBlock** net and a **UNet** — sharing the same conditioning/diffusion machinery.

## Commands

There is a local venv at `.venv` (numpy, scipy, matplotlib, torch). No requirements.txt, no linter, and no test *framework* (the one test file, `tests/test_crystal_generator.py`, runs as a plain script) — scripts are run directly:

```powershell
.venv\Scripts\python.exe generate_dataset.py            # random-field dataset -> data/rve_dataset.npz (slow: FEM solves, multiprocessing)
.venv\Scripts\python.exe generate_dataset_crystal.py    # crystal dataset -> data/rve_dataset_crystal.npz (percolation-gated)
.venv\Scripts\python.exe data_upsampled\upsample_to_64.py  # upsample downloaded 50x50 -> data_upsampled/rve_dataset_upsampled_64.npz (+previews)
.venv\Scripts\python.exe train_DDPM_ResBlock.py         # train flat ResBlock model; writes results_ResBlock/{weights,losses}
.venv\Scripts\python.exe sample_DDPM_ResBlock.py        # sample + FEM-validate; writes results_ResBlock/img
.venv\Scripts\python.exe train_DDPM_UNet.py             # train UNet (64->32->16->8, attn at 16 & 8); writes results_UNet/
.venv\Scripts\python.exe sample_DDPM_UNet.py            # sample + FEM-validate the UNet; writes results_UNet/img
.venv\Scripts\python.exe rve_homogenizationStratis.py   # FEM sanity check + demo plots
```

Quick training smoke test (one forward/backward pass, no full training):

```powershell
.venv\Scripts\python.exe -c "from train_DDPM_ResBlock import _smoke_test; _smoke_test()"
.venv\Scripts\python.exe -c "from train_DDPM_UNet import _smoke_test; _smoke_test()"
```

Crystal-generator island tests (plain asserts, no pytest — detection + rejection of disconnected-island cells):

```powershell
.venv\Scripts\python.exe tests\test_crystal_generator.py
```

There are no CLI arguments — all hyperparameters are module-level constants at the top of each script (section "1. Hyperparameters"); edit them in place.

## Datasets

Four `.npz` datasets coexist. **All rho grids are 64×64 except the raw downloaded one, which is 50×50** (and must be upsampled before the UNet can consume it — see Gotchas). Two label schemas coexist: `properties_raw` (downloaded/upsampled) vs. a full 3×3 `C_hom` (home-generated). `load_dataset` / `_read_rho_c` accept both and reduce each to the same 4-vector `[C11, C12, C22, C33]`.

| File | rho shape | dtype | Label schema | Contents |
|---|---|---|---|---|
| `data/rve_dataset.npz` | (10000, 64, 64) | float32 | 3×3 `C_hom` (+`length_scale`) | random-field (thresholded Gaussian) |
| `data/rve_dataset_crystal.npz` | (58929, 64, 64) | float32 | 3×3 `C_hom` (+`lattice`) | crystal cosine-lattice, percolation-gated |
| `data_downloaded/rve_dataset_downloaded.npz` | (165928, **50, 50**) | uint8 | `properties_raw` = `[C11,C12,C22,C33,vf]` | downloaded 2D orthotropic |
| `data_upsampled/rve_dataset_upsampled_64.npz` | (165928, 64, 64) | uint8 | `properties_raw` (copied through) | ↑ upsampled 50→64 |

## Architecture and data flow

Pipeline order matters; each stage consumes the previous stage's output files:

1. **[rve_homogenizationStratis.py](rve_homogenizationStratis.py)** — standalone FEM library (no torch). Generates random periodic binary microstructures (`rve_random_correlated`: thresholded Gaussian random field) and computes the homogenized 3×3 Voigt stiffness tensor (`homogenize`: Q4 elements, periodic or Dirichlet BCs, three unit-strain load cases). Used by both the dataset generator and the validation step in sampling.
2. **[generate_dataset.py](generate_dataset.py)** — runs `rve_random_correlated` + `homogenize` over random (volume_fraction, length_scale) pairs in a multiprocessing pool → `data/rve_dataset.npz`. **[generate_dataset_crystal.py](generate_dataset_crystal.py)** is a second, crystal-only generator: it imports `homogenize` unchanged and adds `rve_crystal_trig` (periodic cosine-sum "crystal" cells on a square/p4mm or hex/p6mm Bravais lattice; `length_scale` is a fraction of L, same convention as `rve_random_correlated`) plus a periodic-percolation gate `percolates_periodic` + `sample_valid` (4-connectivity on a 3×3 tiling; rejects disconnected-island cells **before** homogenizing, since `void_ratio=1e-9` would otherwise return a silent near-degenerate stiffness). It writes `data/rve_dataset_crystal.npz` with the same `C_hom` schema **plus a `lattice` key** ('square'/'hex'); the realized volume fraction is stored, and the saved count `M ≤ N` because islanded cells are dropped.
3. **[data_upsampled/upsample_to_64.py](data_upsampled/upsample_to_64.py)** — self-contained resolution-upscaler: reads the 50×50 downloaded dataset and writes `data_upsampled/rve_dataset_upsampled_64.npz` at 64×64 (+ `preview_upsample*.png`). Method is a **periodic-aware bicubic resize then re-binarize**: each cell is 2×2-tiled before `F.interpolate` and one period is cropped back out (no seam — matters for the periodic-BC labels), then thresholded at 0.5 to stay strictly binary. Labels (`properties_raw`, `volume_fraction`) are copied through **unchanged**: homogenized stiffness is scale-invariant and the morphology is preserved, so the 50×50 labels stay valid at 64×64 (measured volume-fraction drift is ~0.003 mean). This exists so the UNet (which needs a size divisible by 8) can train on the downloaded set.
4. **[train_DDPM_ResBlock.py](train_DDPM_ResBlock.py)** — conditional DDPM noise predictor (`EpsNet`): **flat** (non-UNet) improved-DDPM-style ResBlocks with AdaGN modulation, conditioned on sinusoidal timestep embedding (128-d) concatenated with an MLP-embedded C_hom vector (32-d). Classifier-free guidance training: conditioning is zeroed with probability `P_UNCOND`. The whole dataset is parked on the GPU and sliced directly (no DataLoader). Consumes `data/rve_dataset_crystal.npz` (its `DATA_PATH`). Outputs to `results_ResBlock/{weights,losses}/`. **Optional self-attention**: set `USE_ATTENTION=True` to interleave a spatial `AttentionBlock` after every `ATTN_EVERY`-th ResBlock (`ATTN_NUM_HEADS` controls head count). Note these attention blocks run at the full 64×64 = 4096 tokens — expensive on this build (see Gotchas); the UNet variant exists to avoid that.
5. **[sample_DDPM_ResBlock.py](sample_DDPM_ResBlock.py)** — imports the model and constants from `train_DDPM_ResBlock`. CFG ancestral sampling toward a target C_hom (chosen via `TARGET_MODE` in `main()`: "real" / "manual" / "isotropic" / "interp"), then closes the loop by running FEM homogenization on the generated samples and plotting target-vs-actual C_hom. Outputs to `results_ResBlock/img/`.
6. **[train_DDPM_UNet.py](train_DDPM_UNet.py)** + **[sample_DDPM_UNet.py](sample_DDPM_UNet.py)** — a parallel **UNet** model family with the **same** conditioning / diffusion / CFG / training-loop machinery (the building blocks `ResBlock`, `AttentionBlock`, embeddings, schedule are **copied**, not imported — the trainer is deliberately standalone; the sampler imports from `train_DDPM_UNet` just like the ResBlock pair). `EpsNet` here is an encoder/bottleneck/decoder UNet with skip connections, downsampling **64→32→16→8** (`CH_MULT`, `N_RES_PER_LEVEL`) and self-attention only at the resolutions in `ATTN_RESOLUTIONS` (default `(16, 8)`) — so attention is cheap (256/64 tokens). `forward(x_t, t, c_norm)` signature and `c_hom_stats.npz` contract are identical to the flat model, so the sampler/FEM loop is unchanged. Its `DATA_PATH` points at `data_upsampled/rve_dataset_upsampled_64.npz` and it supports **dataset mixing** (below). Writes to `results_UNet/`.

### Dataset mixing (UNet trainer only)

`train_DDPM_UNet.py` can blend multiple `.npz` files into one training set (the ResBlock trainer cannot):

- `MIX_DATASETS = False` → single-dataset mode: train on `DATA_PATH`, first `N_USE` samples.
- `MIX_DATASETS = True` → mix the `DATASETS` list of `(path, weight)` entries. Weights are each file's **share** of the final `N_USE` and are normalized internally (so `(3,1)`, `(0.75,0.25)`, `(75,25)` are equivalent). Per-file counts are `round(share·N_USE)` with the rounding remainder handed to the largest shares (`_mix_counts`); the first `count_i` samples are taken in file order from each file, merged, shuffled, and split train/val. **Mixing schemas is fine** — `_read_rho_c` reduces both `properties_raw` and 3×3 `C_hom` to the same 4-vector, and z-norm stats are computed on the merged training split.

### Saved run archives

Completed runs are copied out of `results_*/` into descriptively-named top-level folders (e.g. `UNet with MIXING 80% 2D orthotripic and 20% crystal 25K(total) 500 epochs/`, `UNet with downloaded 64x64 25K training samples 500 epochs/`, `UNet with crysytals 64x64 25K training samples 500 epochs/`, `WEIGHTS of 4Resblocks ...`). Each holds the `weights/` (per-checkpoint `.pth` + `c_hom_stats.npz`), `losses/`, and `img/` for that run. These are read-only snapshots — the live scripts always write back to `results_ResBlock/` and `results_UNet/`.

## Key data conventions that span files

- **C_hom conditioning**: the model conditions on the **4-vector `[C11, C12, C22, C33]`** (`C_RAW_DIM = 4`), z-normalized with **training-set** mean/std. `_read_rho_c`/`load_dataset` build this from either schema — `properties_raw[:, :4]` or the 3×3 `C_hom` via fancy-index `[0,0,1,2],[0,1,1,2]`. The z-norm stats are saved to `.../weights/c_hom_stats.npz` during training and must be reloaded for sampling — **weights and stats files belong together**. (`c_hom_to_vec` defines a 6-vector upper triangle but neither model uses it — it's legacy.)
- **Pixel range**: `rho` is stored as {0,1} on disk (uint8 for downloaded/upsampled, float32 for home-generated), mapped to [-1,1] for diffusion, and generated samples are binarized at threshold 0.0 before FEM validation.
- The all-zeros conditioning vector is the CFG "null" condition (both during training dropout and as `eps_uncond` at sampling).

## Gotchas

- **The UNet needs an input size divisible by 8** (it does three fixed 2× downsamples via stride-2 conv but upsamples with an exact `interpolate(scale_factor=2)`; at a size not divisible by `2^(levels-1)` the encoder floors — e.g. 50→25→13→7 — while the decoder doubles — 7→14 — so the skip-concat mismatches, `RuntimeError: Sizes of tensors must match ... Expected 14 but got 13`). This is why the downloaded 50×50 set is upsampled to 64×64 first (stage 3) rather than fed in raw. 64/32/16/8 divide cleanly.
- **DATA_PATH differs per trainer**: ResBlock → `data/rve_dataset_crystal.npz`; UNet → `data_upsampled/rve_dataset_upsampled_64.npz`. Change these (or the UNet's `DATASETS` mix) to train on a different file.
- **`DATASETS` comment is mislabeled**: the current second entry is `data/rve_dataset.npz`, which is the **random-field** dataset, though the inline comment calls it "crystal" (the actual crystal file is `data/rve_dataset_crystal.npz`). Trust the path, not the comment.
- **`"interp"` target mode hardcodes `properties_raw`** in both samplers (it interpolates between two rows' 4-vectors). It works on the downloaded/upsampled datasets but breaks on the crystal/random-field `C_hom` datasets — use "real"/"manual"/"isotropic" there, or add the same `if "properties_raw" in d` fallback that "real" uses.
- Docstrings and shape comments in `train_DDPM_ResBlock.py` (and a few in the UNet) still say "16×16" / "64×64" in stale places; the actual resolution is `IMG_SIZE = 64`. Trust the constants, not the comments.
- Both training and sampling set `KMP_DUPLICATE_LIB_OK=TRUE` at import time to work around an OpenMP DLL clash on Windows (conda MKL + pip torch). Keep this at the very top, before torch is imported.
- `train_DDPM_ResBlock.py` and `train_DDPM_UNet.py` are deliberately standalone (they import nothing from each other or other trainers); each `sample_*` file imports only from its matching trainer. The ResBlock comment "FFNN/ResNet variants" refers to sibling prototypes not in this folder.
- **Attention/SDPA backend (this build: Win + RTX 5070 / Blackwell sm_120 + torch cu128)**: flash attention is **not compiled** and cuDNN attention is **disabled**, so the only fused `scaled_dot_product_attention` kernel is the memory-efficient one — and it **rejects non-contiguous q,k,v**, silently falling back to the math backend (which materializes a full `T×T` attention matrix). `AttentionBlock` therefore calls `.contiguous()` on q,k,v before SDPA — **keep it**; without it the flat model's 64×64 attention (T=4096) OOMs (~64 GiB) at `BATCH_SIZE=256`. Attention speed also depends strongly on **head_dim**: keep it ~64 (head_dim ≤4 has no kernel → math → OOM); this is why the flat model defaults to `ATTN_NUM_HEADS=1` and the UNet picks heads via `ATTN_HEAD_DIM=64`.
- **Training VRAM is dominated by activation memory, not parameter count.** Cutting params alone (e.g. trimming the deep low-res channels, where most params live) barely changes peak memory; the levers that matter are `BATCH_SIZE`, the high-res channel width (`BASE_CH`), and block count (`N_RES_PER_LEVEL`). The UNet default (`BASE_CH=32`, `N_RES_PER_LEVEL=1`) is ~4.8M params and fits `BATCH_SIZE=256` at ~8.3 GB / ~99% GPU util on the 12 GB card; the larger config (`BASE_CH=64`, `N_RES_PER_LEVEL=2`, ~27M params) spills past 12 GB into shared system RAM and crawls.
- When measuring GPU power/utilization, sample `nvidia-smi` (e.g. `nvidia-smi dmon -s pucm`) from a **separate process** — polling it from a thread inside the training Python process gives a bogus near-idle reading (GIL starves the training loop during the sample).
- `generate_dataset_crystal.py` draws `VF_RANGE=(0.5,0.7)` on purpose: cosine lattices only percolate (form a load-bearing network) in the higher-VF regime; below ~0.5 the solid pinches into disconnected dots that the gate rejects. So the crystal dataset's volume-fraction distribution is skewed high, and the saved count is below the requested `N` (rejected-as-island count is printed at the end of the run).
