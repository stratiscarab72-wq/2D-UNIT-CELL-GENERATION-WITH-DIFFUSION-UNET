"""
2D RVE Generator and Numerical Homogenization
==============================================
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt


# =============================================================================
# 1. Constitutive matrices (Voigt notation)
# =============================================================================

def plane_strain_D(E: float, nu: float) -> np.ndarray:
    """Plane-strain elasticity matrix (3 x 3, Voigt) for an isotropic phase."""
    c = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return c * np.array([[1.0 - nu, nu,       0.0],
                         [nu,       1.0 - nu, 0.0],
                         [0.0,      0.0,      0.5 * (1.0 - 2.0 * nu)]])


def plane_stress_D(E: float, nu: float) -> np.ndarray:
    """Plane-stress elasticity matrix (3 x 3, Voigt) for an isotropic phase."""
    c = E / (1.0 - nu * nu)
    return c * np.array([[1.0, nu,  0.0],
                         [nu,  1.0, 0.0],
                         [0.0, 0.0, 0.5 * (1.0 - nu)]])


# =============================================================================
# 2. Q4 element stiffness on a regular h x h square (2x2 Gauss quadrature)
# =============================================================================

def q4_element_stiffness(D: np.ndarray, h: float):
    """
    Bilinear Q4 element stiffness for a square element of side h with full
    2x2 Gauss quadrature.

    Node ordering is counterclockwise from the bottom-left corner.
    DOF ordering per element is [u1, v1, u2, v2, u3, v3, u4, v4].

    Returns
    -------
    Ke : (8, 8) ndarray
        Element stiffness matrix.
    B_list : list of (3, 8) ndarrays
        Strain-displacement matrices at the 4 Gauss points (for stress recovery).
    """
    g = 1.0 / np.sqrt(3.0)
    gauss_pts = [(-g, -g), (g, -g), (g, g), (-g, g)]   # weights are all 1

    Ke = np.zeros((8, 8))
    B_list = []
    detJ = (0.5 * h) ** 2  # constant on a regular element

    for xi, eta in gauss_pts:
        # Shape-function derivatives w.r.t. natural coordinates (xi, eta)
        dN_dxi = 0.25 * np.array([
            [-(1 - eta),  (1 - eta),  (1 + eta), -(1 + eta)],
            [-(1 - xi),  -(1 + xi),   (1 + xi),   (1 - xi) ],
        ])  # shape (2, 4)

        # On a regular square element J = (h/2) * I, so dN/dx = (2/h) * dN/dxi
        dN_dx = (2.0 / h) * dN_dxi

        # Build B (3 x 8): rows are [exx, eyy, gamma_xy], columns interleave (u, v)
        B = np.zeros((3, 8))
        B[0, 0::2] = dN_dx[0]   # dNi/dx -> exx
        B[1, 1::2] = dN_dx[1]   # dNi/dy -> eyy
        B[2, 0::2] = dN_dx[1]   # dNi/dy -> gamma_xy (u-DOF part)
        B[2, 1::2] = dN_dx[0]   # dNi/dx -> gamma_xy (v-DOF part)

        Ke += (B.T @ D @ B) * detJ
        B_list.append(B)

    return Ke, B_list


# =============================================================================
# 3. Mesh utilities (works only for structured grid on the square [0, L] x [0, L])
# =============================================================================

def build_connectivity(n: int) -> np.ndarray:
    """
    Build the element->global-DOF map for a structured n x n Q4 mesh.

    Conventions
    -----------
    Node id:        nid(i, j) = i + j * (n + 1),       i,j in [0, n].
    Element id:     eid(ie, je) = ie + je * n,         ie,je in [0, n-1].
        n0 = nid(ie,   je),     n1 = nid(ie+1, je),
        n2 = nid(ie+1, je+1),   n3 = nid(ie,   je+1).
    """
    nn = n + 1
    ie, je = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    n0 = ie       + je       * nn
    n1 = (ie + 1) + je       * nn
    n2 = (ie + 1) + (je + 1) * nn
    n3 = ie       + (je + 1) * nn
    elem_nodes = np.stack([n0, n1, n2, n3], axis=-1).reshape(-1, 4)  # (Ne, 4)

    Ne = n * n
    elem_dofs = np.empty((Ne, 8), dtype=np.int64)
    elem_dofs[:, 0::2] = 2 * elem_nodes
    elem_dofs[:, 1::2] = 2 * elem_nodes + 1
    return elem_dofs


def node_coordinates(n: int, L: float = 1.0):
    """Return (X, Y) arrays of node coordinates indexed by (i, j)."""
    h = L / n
    nn = n + 1
    i_idx, j_idx = np.meshgrid(np.arange(nn), np.arange(nn), indexing='ij')
    return i_idx * h, j_idx * h


# =============================================================================
# 4. RVE generators (rho[i, j] in {0, 1})
# =============================================================================

def rve_random_uncorrelated(n: int, volume_fraction: float = 0.5,
                            seed: int | None = None) -> np.ndarray:
    """Bernoulli noise: each element is material with probability vf."""
    rng = np.random.default_rng(seed)
    return (rng.uniform(0.0, 1.0, size=(n, n)) < volume_fraction).astype(float)


def rve_random_correlated(n: int, volume_fraction: float = 0.5,
                          length_scale: float = 0.1,
                          seed: int | None = None) -> np.ndarray:
    """
    Smooth, *periodic* random RVE generated by thresholding a band-limited
    Gaussian random field. `length_scale` is the characteristic feature size
    in units of L (so 0.1 means features ~10% of the RVE side).
    """
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((n, n))
    kx = np.fft.fftfreq(n) * n  # cycles per L
    KX, KY = np.meshgrid(kx, kx, indexing='ij')
    K2 = KX * KX + KY * KY
    k_cutoff = 1.0 / max(length_scale, 1.0 / n)  # cycles per L
    H = np.exp(-K2 / (2.0 * k_cutoff * k_cutoff))
    field = np.real(np.fft.ifft2(np.fft.fft2(white) * H))
    threshold = np.quantile(field, 1.0 - volume_fraction)
    return (field >= threshold).astype(float)


def rve_circular_inclusion(n: int, radius_fraction: float = 0.3,
                           inclusion_is_void: bool = True) -> np.ndarray:
    """Single circular inclusion at the RVE centre."""
    h = 1.0 / n
    x = np.linspace(0.5 * h, 1.0 - 0.5 * h, n)
    X, Y = np.meshgrid(x, x, indexing='ij')
    inside = np.sqrt((X - 0.5) ** 2 + (Y - 0.5) ** 2) <= radius_fraction
    return (~inside).astype(float) if inclusion_is_void else inside.astype(float)


# =============================================================================
# 5. Sparse global stiffness assembly (vectorized)
# =============================================================================

def assemble_K(rho: np.ndarray, Ke_full: np.ndarray, elem_dofs: np.ndarray,
               void_ratio: float = 1e-9):
    """
    Assemble the global stiffness K = sum_e (scaling[e] * Ke_full)
    with scaling[e] = void_ratio + (1 - void_ratio) * rho[e].

    void_ratio > 0 (e.g. 1e-9) keeps K non-singular even when material clusters
    are disconnected.

    Returns
    -------
    K : (ndof, ndof) CSR sparse matrix
    scaling : (Ne,) ndarray of element stiffness scalings
    """
    Ne = elem_dofs.shape[0]
    n = int(round(np.sqrt(Ne)))
    nn = n + 1
    ndof = 2 * nn * nn

    scaling = void_ratio + (1.0 - void_ratio) * rho.reshape(-1).astype(float)

    # Vectorized COO triplets (only if RVEs get too big):
    #   row[e, i, j] = elem_dofs[e, i]   (independent of j)
    #   col[e, i, j] = elem_dofs[e, j]   (independent of i)
    rows = np.repeat(elem_dofs.flatten(), 8)            # length Ne*64
    cols = np.tile(elem_dofs, 8).flatten()              # length Ne*64
    vals = (scaling[:, None, None] *
            Ke_full[None, :, :]).reshape(-1)            # length Ne*64

    K = sp.coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsr()
    return K, scaling


# =============================================================================
# 6. Boundary conditions for homogenization
# =============================================================================

def _eps_voigt_to_tensor(eps_voigt) -> np.ndarray:
    """[exx, eyy, gamma_xy] (engineering) -> 2x2 symmetric strain tensor."""
    e11, e22, gxy = eps_voigt
    return np.array([[e11,       0.5 * gxy],
                     [0.5 * gxy, e22      ]])


# ---- Linear displacement (Dirichlet) BCs ------------------------------------

def solve_displacement_bcs(K: sp.spmatrix, eps_voigt, n: int, L: float):
    """
    Impose u = eps_bar . x on every boundary node, then solve K u = 0 for
    the interior. Returns the full displacement vector.
    """
    nn = n + 1
    ndof = 2 * nn * nn
    h = L / n

    i_idx, j_idx = np.meshgrid(np.arange(nn), np.arange(nn), indexing='ij')
    is_bnd = (i_idx == 0) | (i_idx == n) | (j_idx == 0) | (j_idx == n)
    bnd_nid = (i_idx[is_bnd] + j_idx[is_bnd] * nn).astype(np.int64)
    x_b = i_idx[is_bnd] * h
    y_b = j_idx[is_bnd] * h

    eps_t = _eps_voigt_to_tensor(eps_voigt)
    ux_b = eps_t[0, 0] * x_b + eps_t[0, 1] * y_b
    uy_b = eps_t[1, 0] * x_b + eps_t[1, 1] * y_b

    bnd_dofs = np.concatenate([2 * bnd_nid, 2 * bnd_nid + 1])
    bnd_vals = np.concatenate([ux_b, uy_b])
    free_dofs = np.setdiff1d(np.arange(ndof, dtype=np.int64), bnd_dofs)

    Kff = K[free_dofs, :][:, free_dofs].tocsc()
    Kfb = K[free_dofs, :][:, bnd_dofs]
    rhs = -Kfb @ bnd_vals
    u_free = spsolve(Kff, rhs)

    u = np.zeros(ndof)
    u[free_dofs] = u_free
    u[bnd_dofs] = bnd_vals
    return u


# ---- Periodic BCs via master-slave elimination ------------------------------

def build_periodic_T(n: int, eps_voigt, L: float):
    """
    Build the master-slave map
            u_full = T u_master + u_off
    enforcing periodic BCs with imposed macroscopic strain `eps_voigt`.

    Master nodes : (i, j) with i in [0, n-1], j in [0, n-1] and (i, j) != (0, 0).
    Slave nodes  : right column (i = n), top row (j = n), and the (n, n) corner.
    Fixed        : the (0, 0) corner (eliminates rigid body translation).
    """
    nn = n + 1
    ndof = 2 * nn * nn
    eps_t = _eps_voigt_to_tensor(eps_voigt)

    n_master_dofs = 2 * (n * n - 1)
    rows, cols, vals = [], [], []
    u_off = np.zeros(ndof)

    def master_dof(i: int, j: int, alpha: int):
        """DOF index in the master vector (or None for the pinned corner)."""
        if i == 0 and j == 0:
            return None
        return 2 * ((i + j * n) - 1) + alpha

    for j in range(nn):
        for i in range(nn):
            nid = i + j * nn
            # Image (master) node and offset induced by macroscopic strain
            if i < n and j < n:
                im, jm = i, j
                ox, oy = 0.0, 0.0
            elif i == n and j < n:
                im, jm = 0, j
                ox = eps_t[0, 0] * L
                oy = eps_t[1, 0] * L
            elif j == n and i < n:
                im, jm = i, 0
                ox = eps_t[0, 1] * L
                oy = eps_t[1, 1] * L
            else:                                      # (n, n) corner
                im, jm = 0, 0
                ox = (eps_t[0, 0] + eps_t[0, 1]) * L
                oy = (eps_t[1, 0] + eps_t[1, 1]) * L

            for alpha, off in ((0, ox), (1, oy)):
                d = 2 * nid + alpha
                m = master_dof(im, jm, alpha)
                if m is not None:
                    rows.append(d); cols.append(m); vals.append(1.0)
                u_off[d] = off

    T = sp.coo_matrix((vals, (rows, cols)),
                      shape=(ndof, n_master_dofs)).tocsr()
    return T, u_off


def solve_periodic_bcs(K: sp.spmatrix, eps_voigt, n: int, L: float):
    """Solve K u = 0 with periodic BCs and imposed macroscopic strain."""
    T, u_off = build_periodic_T(n, eps_voigt, L)
    K_red = (T.T @ K @ T).tocsc()
    f_red = -T.T @ (K @ u_off)
    u_master = spsolve(K_red, f_red)
    return T @ u_master + u_off


# =============================================================================
# 7. Volume-averaged stress
# =============================================================================

def average_stress(u: np.ndarray, elem_dofs: np.ndarray, B_list,
                   D: np.ndarray, scaling: np.ndarray, h: float, L: float):
    """Volume-average Voigt stress over the entire RVE."""
    u_e = u[elem_dofs]                                      # (Ne, 8)
    sigma_int = np.zeros(3)
    detJ = (0.5 * h) ** 2
    for B in B_list:
        eps_g = u_e @ B.T                                   # (Ne, 3)
        sigma_g = scaling[:, None] * (eps_g @ D.T)          # (Ne, 3)
        sigma_int += sigma_g.sum(axis=0) * detJ
    return sigma_int / (L * L)


# =============================================================================
# 8. Main homogenization driver
# =============================================================================

def homogenize(rho: np.ndarray, *, E: float = 1.0, nu: float = 0.3,
               void_ratio: float = 1e-9, L: float = 1.0,
               bc_type: str = 'periodic'):
    """
    Compute the homogenized elasticity tensor C_hom (3 x 3, Voigt).

    Three unit-strain load cases are solved (eps_xx, eps_yy, gamma_xy = 1)
    and C_hom is assembled column-by-column from the volume-averaged stress.

    Parameters
    ----------
    rho        : (n, n) array in {0, 1}, material indicator field
    E, nu      : bulk-phase elastic constants (plane strain)
    void_ratio : stiffness ratio of void to bulk (small > 0 for stability)
    L          : RVE side length
    bc_type    : 'periodic' or 'displacement'

    Returns
    -------
    C_hom : (3, 3) ndarray, symmetric homogenized stiffness in Voigt form.
    u_list : list of 3 displacement vectors (one per load case).
    """
    n = rho.shape[0]
    h = L / n
    elem_dofs = build_connectivity(n)
    D = plane_strain_D(E, nu)
    Ke_full, B_list = q4_element_stiffness(D, h)
    K, scaling = assemble_K(rho, Ke_full, elem_dofs, void_ratio)

    if bc_type == 'periodic':
        solver = solve_periodic_bcs
    elif bc_type == 'displacement':
        solver = solve_displacement_bcs
    else:
        raise ValueError(f"unknown bc_type {bc_type!r}; "
                         "use 'periodic' or 'displacement'")

    eps_cases = np.eye(3)
    C_hom = np.zeros((3, 3))
    u_list = []

    for k in range(3):
        u = solver(K, eps_cases[k], n, L)
        u_list.append(u)
        C_hom[:, k] = average_stress(u, elem_dofs, B_list, D, scaling, h, L)

    # Symmetrize to remove numerical noise
    C_hom = 0.5 * (C_hom + C_hom.T)
    return C_hom, u_list


# =============================================================================
# 9. Helpers: effective isotropic moduli
# =============================================================================

def isotropic_moduli_from_C(C_hom: np.ndarray, plane: str = 'strain'):
    """Best-fit isotropic (E_eff, nu_eff) from C_hom assuming near-isotropy."""
    c11 = 0.5 * (C_hom[0, 0] + C_hom[1, 1])
    c12 = C_hom[0, 1]
    if plane == 'strain':
        nu_eff = c12 / (c11 + c12)
        E_eff = c11 * (1 + nu_eff) * (1 - 2 * nu_eff) / (1 - nu_eff)
    elif plane == 'stress':
        nu_eff = c12 / c11
        E_eff = c11 * (1 - nu_eff * nu_eff)
    else:
        raise ValueError(plane)
    return E_eff, nu_eff


# =============================================================================
# 10. Visualisation
# =============================================================================

def plot_rve(rho: np.ndarray, ax=None, title: str = ""):
    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.imshow(rho.T, origin='lower', cmap='gray_r',
              interpolation='nearest', extent=(0, 1, 0, 1))
    ax.set_xlabel('x'); ax.set_ylabel('y')
    ax.set_aspect('equal'); ax.set_title(title)
    return ax


def plot_von_mises(rho, u, elem_dofs, B_list, D, scaling, h,
                   ax=None, title: str = ""):
    """Element-averaged von Mises stress field for one load case."""
    Ne = elem_dofs.shape[0]
    n = int(round(np.sqrt(Ne)))
    u_e = u[elem_dofs]
    sigma_e = np.zeros((Ne, 3))
    for B in B_list:
        sigma_e += scaling[:, None] * ((u_e @ B.T) @ D.T)
    sigma_e *= 0.25  # average over the 4 Gauss points
    svm = np.sqrt(sigma_e[:, 0] ** 2 - sigma_e[:, 0] * sigma_e[:, 1]
                  + sigma_e[:, 1] ** 2 + 3 * sigma_e[:, 2] ** 2)
    field = svm.reshape(n, n)

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(field.T, origin='lower', cmap='viridis',
                   interpolation='nearest', extent=(0, 1, 0, 1))
    plt.colorbar(im, ax=ax, label=r'$\sigma_{vm}$')
    ax.set_aspect('equal'); ax.set_title(title)
    return ax


# =============================================================================
# 11. MAIN 
# =============================================================================

if __name__ == "__main__":

    # ---- 1. Perform Sanity check: full material should reproduce the bulk D ---------
    print("=" * 72)
    print("Sanity check: rho == 1 should reproduce the bulk D matrix")
    print("=" * 72)
    n_test = 32
    rho_full = np.ones((n_test, n_test))
    C_full, _ = homogenize(rho_full, E=1.0, nu=0.3, bc_type='periodic')
    D_bulk = plane_strain_D(1.0, 0.3)
    print("C_hom (periodic):")
    print(np.array2string(C_full, precision=4, suppress_small=True))
    print("\nBulk D:")
    print(np.array2string(D_bulk, precision=4, suppress_small=True))
    print(f"\nmax abs diff = {np.max(np.abs(C_full - D_bulk)):.3e}")

    # ---- 2. Random binary RVE: 64 x 64 --------------------------------------
    print("\n" + "=" * 72)
    print("Random correlated binary RVE, 64 x 64, vf = 0.6, length scale = 0.08")
    print("=" * 72)
    n = 64
    rho = rve_random_correlated(n=n, volume_fraction=0.6,
                                length_scale=0.08, seed=42)
    print(f"actual volume fraction       = {rho.mean():.4f}")

    Cp, u_per  = homogenize(rho, E=1.0, nu=0.3, bc_type='periodic')
    Cd, u_disp = homogenize(rho, E=1.0, nu=0.3, bc_type='displacement')

    print("\nC_hom (periodic):")
    print(np.array2string(Cp, precision=4, suppress_small=True))
    print("\nC_hom (linear-displacement):")
    print(np.array2string(Cd, precision=4, suppress_small=True))

    Ep, nup = isotropic_moduli_from_C(Cp)
    Ed, nud = isotropic_moduli_from_C(Cd)
    print(f"\n  Effective (periodic)   : E_eff = {Ep:.4f}, nu_eff = {nup:.4f}")
    print(f"  Effective (Dirichlet)  : E_eff = {Ed:.4f}, nu_eff = {nud:.4f}")
    print("  (Hill-Mandel: linear-displacement BCs give an upper bound on C.)")

    # Symmetry & positive-definiteness checks
    print(f"\n  ||C_p - C_p^T||_inf    = {np.max(np.abs(Cp - Cp.T)):.3e}")
    print(f"  eigenvalues (periodic) = {np.linalg.eigvalsh(Cp)}")

    # ---- 3. Visualisation ---------------------------------------------------
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    plot_rve(rho, ax=axes[0], title="RVE  (1 = material, 0 = void)")

    h = 1.0 / n
    elem_dofs = build_connectivity(n)
    D = plane_strain_D(1.0, 0.3)
    Ke, B_list = q4_element_stiffness(D, h)
    _, scaling = assemble_K(rho, Ke, elem_dofs, void_ratio=1e-9)

    case_titles = [r'$\bar\varepsilon = (1, 0, 0)$',
                   r'$\bar\varepsilon = (0, 1, 0)$',
                   r'$\bar\gamma_{xy} = 1$  (periodic)']
    for k in range(3):
        plot_von_mises(rho, u_per[k], elem_dofs, B_list, D, scaling, h,
                       ax=axes[k + 1], title=case_titles[k])
    plt.tight_layout()
    plt.show()

