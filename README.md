# Inverse design of 2D microstructures with a conditional diffusion model

This repository generates 2D periodic two-phase microstructures (64×64 pixels, solid/void) that have a **target stiffness**.

You give the model a target homogenized stiffness `[C11, C12, C22, C33]`. A conditional denoising diffusion model (DDPM) then draws microstructures for that target. A finite-element (FEM) homogenization code checks each generated structure by computing its real stiffness. The same FEM code was used to label the training data.

```
target C_hom  ->  DDPM (UNet)  ->  64x64 microstructure  ->  FEM homogenization  ->  actual C_hom
```

More details are in the technical report: _[link to report]_

---

## Repository contents

| File / folder | What it does |
|---|---|
| `train_DDPM_UNet.py` | Trains the conditional DDPM (a UNet with self-attention). The settings at the top of the file are the ones used for the 550-epoch, 21.7M-parameter model. |
| `sample_DDPM_UNet.py` | Loads a trained model, generates 16 microstructures for one target stiffness, checks each one with FEM and saves the figures. |
| `sample_DDPM_UNet_parity.py` | Parity test: draws 1000 target stiffnesses the model never saw in training, generates 4 structures for each, runs FEM on all of them and plots target vs. achieved stiffness (with R²). |
| `rve_homogenization.py` | The FEM homogenization code (numpy/scipy only). `homogenize(rho)` takes a 0/1 image and returns its 3×3 effective stiffness matrix (plane stress, periodic boundary conditions). |
| `data/rve_dataset_upsampled_64_relabeled.npz` | Full dataset: 165,928 microstructures at 64×64, labelled with our FEM code. |
| `data/rve_dataset_64_unique.npz` | The same dataset with exact duplicate images removed: 90,245 unique microstructures. The 550-epoch model was trained on this file. |
| `weights/unet_21M_550ep/` | Trained weights of the large model (21.7M parameters, 550 epochs). |
| `weights/unet_5M_350ep/` | Trained weights of the smaller model (4.8M parameters, 350 epochs). |

---

## Dataset

Each `.npz` file contains:

| Key | Shape | Meaning |
|---|---|---|
| `rho` | (N, 64, 64) uint8 | Microstructure: 1 = solid, 0 = void. Periodic in both directions. |
| `properties_raw` | (N, 5) float32 | `[C11, C12, C22, C33, vf]`: homogenized stiffness (Voigt notation) and volume fraction |
| `volume_fraction` | (N,) float32 | Solid volume fraction |

The unique file also has:

| Key | Meaning |
|---|---|
| `source_index` | Index of the image in the full dataset |
| `n_copies` | How many times the image appears in the full dataset |

**Where the data comes from:**
1. The microstructures come from the public 50×50 [2D Orthotropic Unit Cell Dataset](https://github.com/Daicong-Da/2D-Orthotropic-Unit-Cell-Dataset) by Da et al. (2022), see [Citation](#citation).
2. We upscaled them to 64×64 with periodic bicubic interpolation and re-binarized them. The UNet needs a size divisible by 8.
3. We recomputed every stiffness label on the 64×64 images with `rve_homogenization.py`. The material is E = 1, ν = 0.3, plane stress, and the void phase has stiffness 1e-9·E.

---

## Pipeline

How the files work together:

1. **Data.** `rve_dataset_64_unique.npz` holds the microstructures and their stiffness labels. The labels were computed with `rve_homogenization.py`.
2. **Train.** `train_DDPM_UNet.py` reads the dataset and trains the model. It writes the weights, `model_config.json` and `c_hom_stats.npz` into a `weights/` folder.
3. **Generate.** `sample_DDPM_UNet.py` loads that `weights/` folder (or one of the provided ones), generates microstructures for a target stiffness and checks them with `rve_homogenization.py`.
4. **Evaluate.** `sample_DDPM_UNet_parity.py` takes a `weights/` folder copied into `parity/`, generates structures for 1000 unseen targets, checks them all with `rve_homogenization.py` and makes the parity plot.

```
dataset (.npz) --> train_DDPM_UNet.py --> weights/ --> sample_DDPM_UNet.py ---------> samples + FEM check
                                                   \-> sample_DDPM_UNet_parity.py --> parity plot
                        rve_homogenization.py: labels the data and checks every generated sample
```

You can skip step 2 and use the provided weights directly.

---

## Usage

There are no command-line arguments. All settings are constants at the top of each script. Edit them there and run the script from the repository root.

**Train a model**
```bash
python train_DDPM_UNet.py
```
- Set `DATA_PATH`, `N_USE`, `EPOCHS`, `BATCH_SIZE` and the architecture (`BASE_CH`, `CH_MULT`) at the top of the file.
- Results go to `results_UNet/` (`weights/`, `losses/`).
- The large model needs about 11 GB of GPU memory at batch 192.

**Generate microstructures for a target**
```bash
python sample_DDPM_UNet.py
```
- Point `WEIGHTS_PATH`, `STATS_PATH` and `CONFIG_PATH` at a weights folder.
- In `main()`, choose `TARGET_MODE`:
  - `"real"`: take the target from a row of the dataset
  - `"manual"`: type in `[C11, C12, C22, C33]` yourself
- The script saves:
  - the generated samples
  - the denoising trajectory
  - a comparison of target and FEM stiffness
  - the loss curves

**Parity test**
```bash
python sample_DDPM_UNet_parity.py
```
- Copy a weights folder into `parity/`. The script reads everything else from its `model_config.json`.
- It writes these to `parity/`:
  - `parity_UNet_*.png`: the plot
  - `parity_UNet_*.npz`: all targets and results
  - `parity_UNet_*.json`: R² and errors per component

**Homogenize your own microstructure**
```python
import numpy as np
from rve_homogenization import homogenize

rho = np.load("data/rve_dataset_64_unique.npz")["rho"][0]   # any 0/1 image
C, _ = homogenize(rho, bc_type="periodic")                  # 3x3 Voigt stiffness (+ displacement fields)
print(C)
```

---

## Citation

The microstructures in the dataset come from:

> Daicong Da, Yu-Chin Chan, Liwei Wang, and Wei Chen. Data-driven and topological design of structural metamaterials for fracture resistance. *Extreme Mechanics Letters*, 50:101528, 2022.

Original dataset: https://github.com/Daicong-Da/2D-Orthotropic-Unit-Cell-Dataset

If you use this dataset, please cite the paper above.

---

## Contact

**Ioannis Kalogeris**, Assistant Professor  
School of Mechanical Engineering, National Technical University of Athens (NTUA)  
Email: ikalogeris@mail.ntua.gr
