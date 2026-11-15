"""
f2a0_fit.py -- func0 (ch1 tdTomato mean) -> anat0 hop ("f2a0"), ported from David Tadres's whole_brain_imaging_2
(read-only copy in ~/Projects/refs/whole_brain_imaging_2). Ported, not imported (his modules hardcode K:\\ paths and
open logs on import).

Sources:
  block_for, ncc_place, origin_from_p0, placed ... subvolume_4/sv4_03_bridge.py:45-47, 74-104
  block_mean, to_ants, corr_in_mask .............. subvolume_4/sv4_common.py:126-130, 150-157, 196-197
  NCC placement inputs (anat0 2 um block mean,
    func0 native, 4 um search) ................... subvolume_4/sv4_03_bridge.py:173-178 (place_fly :134-161);
                                                   subvolume_4.3/s43_04_hop_rigid.py:136-138
  hop fit ('default' candidate) and score ........ subvolume_4.1/s41_02_within_fly_affines.py:62-66, 69-95, 143-158

David's hop 1 (s41_02): fixed = anat0 mean at native 0.6528 x 0.6528 x 1 um, moving = func0 ch1 mean at native
2.611 x 2.611 x 5 um, both normalised (99.9th percentile -> 1, clipped) and placed at the NCC origins; ANTs
ants.registration(type_of_transform="Affine", initial_transform="Identity") with ANTsPy's default pyramid (MI);
'default' candidate. His 'refined' candidate starts from the sv4_03 2 um fit, which is not available here.
Kept by the correlation after a 1 um Gaussian blur, where the warped func0 landed and anat0 is above its 40th
percentile (s41_02:62-66).

Frames: anat0 physical = D q0 (origin 0), func0 physical = D qf (origin 0), D = LSP direction, q = index-um.
The written f2a0_affine.mat maps anat0 physical -> func0 physical (ANTs fixed -> moving), i.e. used as
ants.apply_transforms(fixed=anat0, moving=func0, [f2a0_affine.mat]); in a chain after a0a1_rigid.mat:
apply_transforms(fixed=anat1, moving=func0, [a0a1_rigid.mat, f2a0_affine.mat]).
"""
import os

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

import a0a1_fit as F

PERCENTILE_NORM = 99.9
SMOOTH_UM = 1.0                     # s41_02:45


def block_for(spacing, target=2.0):
    """sv4_03_bridge.py:45-46."""
    return tuple(max(int(round(target / s)), 1) for s in spacing)


def block_mean(vol, f):
    """sv4_common.py:126-130."""
    fx, fy, fz = f
    X, Y, Z = [(s // k) * k for s, k in zip(vol.shape, f)]
    return vol[:X, :Y, :Z].reshape(X // fx, fx, Y // fy, fy, Z // fz, fz).mean(axis=(1, 3, 5)).astype(np.float32)


def to_ants(vol, spacing, normalise=True, origin=None):
    """sv4_common.py:150-157 (+ sv4_03 placed, :101-104): LSP direction; 99.9th percentile -> 1, clipped."""
    import ants
    v = np.ascontiguousarray(vol, dtype=np.float32)
    if normalise:
        v = np.clip(v / max(np.percentile(v, PERCENTILE_NORM), 1e-6), 0, 1)
    img = ants.from_numpy(v, spacing=tuple(float(s) for s in spacing), direction=F.direction())
    if origin is not None:
        img.set_origin(tuple(float(o) for o in origin))
    return img


def ncc_place(vol, sp_vol, sub, sp_sub, search_um=4.0):
    """sv4_03_bridge.py:74-93, unchanged: index-um position p0 of the sub's voxel (0,0,0) in the volume's frame, from
    normalised cross-correlation on an isotropic search_um grid (volume zero-padded by a quarter of the sub);
    returns (p0_um, peak, margin)."""
    import ants
    from skimage.feature import match_template
    iso = (search_um,) * 3
    v = ants.resample_image(to_ants(vol, sp_vol, normalise=False), iso, use_voxels=False, interp_type=0).numpy()
    s = ants.resample_image(to_ants(sub, sp_sub, normalise=False), iso, use_voxels=False, interp_type=0).numpy()
    pad = tuple(int(np.ceil(0.25 * n)) + 1 for n in s.shape)
    vp = np.pad(v, [(p, p) for p in pad])
    r = match_template(vp, s, pad_input=False)
    ijk = np.unravel_index(int(np.argmax(r)), r.shape)
    peak = float(r.max())
    r2 = r.copy()
    r2[tuple(slice(max(i - 5, 0), i + 6) for i in ijk)] = -1
    return tuple(float((i - p) * search_um) for i, p in zip(ijk, pad)), peak, float(peak - r2.max())


def score(fixed_np, warped_np, spacing):
    """s41_02:62-66: corr after a SMOOTH_UM blur, where the moving image landed and the fixed image has signal."""
    m = (warped_np > 0) & (fixed_np > np.percentile(fixed_np, 40))
    sig = [SMOOTH_UM / s for s in spacing]
    a, b = gaussian_filter(fixed_np, sig), gaussian_filter(warped_np, sig)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def register_affine(fixed, moving, seed, type_of_transform="Affine", initial_transform="Identity"):
    """s41_02:77-86 'default': ants.registration(Affine, initial_transform='Identity'), ANTsPy defaults otherwise.
    PORT: seeded through ants.config._random_seed (ANTsPy 0.6.3 swallows random_seed=; see
    scripts/jrc_bridge/common.py register); bit-reproducible only with ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1.
    Step 2b (not David's): type_of_transform='Rigid' and an initial-transform file (a fixed func0-side shear); ANTsPy
    collapses the initial transform and the fitted one into the single output affine (-z 1)."""
    import ants
    old = ants.config._random_seed
    ants.config._random_seed = int(seed)
    try:
        r = ants.registration(fixed, moving, type_of_transform=type_of_transform, initial_transform=initial_transform,
                              verbose=False)
    finally:
        ants.config._random_seed = old
    M = F.read_affine(r["fwdtransforms"][0])
    warped = r["warpedmovout"].numpy()
    for p in set(r.get("fwdtransforms", []) + r.get("invtransforms", [])):     # sv4_common.cleanup_ants_tmp
        try:
            os.remove(p)
        except OSError:
            pass
    return M, warped


def translate(v):
    M = np.eye(4)
    M[:3, 3] = v
    return M


def f2a_from_mat(M, Dm):
    """func0 index-um -> anat0 index-um for M = anat0 physical (origin 0) -> func0 physical (origin 0)."""
    Mi = np.linalg.inv(M)

    def f(qf):
        pf = np.atleast_2d(qf) @ Dm.T
        p0 = pf @ Mi[:3, :3].T + Mi[:3, 3]
        return p0 @ Dm                                              # Dm orthonormal
    return f


def index_matrix(M, Dm):
    """(A, b) of the func0 -> anat0 map in index-um: q0 = A qf + b."""
    Mi = np.linalg.inv(M)
    return Dm.T @ Mi[:3, :3] @ Dm, Dm.T @ Mi[:3, 3]


def decompose_affine(A):
    """Polar decomposition A = R P (R rotation, P symmetric stretch): rotation (Euler xyz, total angle), principal
    stretches (singular values), P's diagonal (scale along x, y, z) and off-diagonal (shear) terms, and A's own
    diagonal / off-diagonal terms (the form David quotes: 'y scale', 'yz shear', subvolume_4.2/PLAN.md:553)."""
    U, s, Vt = np.linalg.svd(A)
    R = U @ Vt
    P = R.T @ A
    rv = Rotation.from_matrix(R)
    return dict(euler_xyz_deg=rv.as_euler("xyz", degrees=True).tolist(),
                rotation_angle_deg=float(np.degrees(np.linalg.norm(rv.as_rotvec()))),
                principal_stretches=s.tolist(), stretch_diag_xyz=np.diag(P).tolist(),
                stretch_offdiag=dict(xy=float(P[0, 1]), xz=float(P[0, 2]), yz=float(P[1, 2])),
                det=float(np.linalg.det(A)), matrix_diag_xyz=np.diag(A).tolist(),
                matrix_offdiag=dict(xy=float(A[0, 1]), yx=float(A[1, 0]), xz=float(A[0, 2]), zx=float(A[2, 0]),
                                    yz=float(A[1, 2]), zy=float(A[2, 1])))
