"""
a0a1_fit.py -- bounded rigid refinement of the metadata placement of anat0 (subvolume anatomy) in anat1 (whole brain)
and its edge-free validation, ported from David Tadres's whole_brain_imaging_2 (read-only copy in
~/Projects/refs/whole_brain_imaging_2; "s42_15" = subvolume_4.2/s42_15_a0a1_metadata_rigid.py). Ported, not imported
(his modules hardcode K:\\ paths). Function bodies are kept as in the original; changes are marked "PORT:".

Sources (s42_15 file:line unless stated):
  constants .................. :119-142
  lcn, blur, plane_norm ...... :287-309        zstretch, _window_sum2, _inside_rect, plane_profile ... :312-397
  rot, Ab_from, mat_from_Ab .. :401-423        Ab_from_mat, decompose ......... :426-439
  read_affine, write_affine .. :166-183        Problem (grid + Powell fit) .... :443-512
  y_profile .................. :515-524        ValFrame ....................... :528-571
  depth_fit .................. :574-606        calib_sigma .................... :609-624
  func0_check ................ :641-681        ants_check ..................... :685-706
  direction(): anatomical_orientation.make_direction_3d_for_ants("LSP")
               (~/Projects/refs/anatomical_orientation/src/anatomical_orientation/orientation_utils.py:53-59, 75-97)

Frames: q = anat0 index-um, u = anat1 index-um (index x spacing, origin 0, array axes LSP). The hop is
u = A q + b with A = S R, b = c0 + start + t - A c0 (c0 = anat0 centre).
"""
import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, map_coordinates
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

# ----------------------------------------------------------------------------------------------- constants (s42_15:119-142)
BLUR_UM, LCN_UM = 1.0, 8.0
EDGE_PLANES, ERODE_PX, DARK = 4, 3, 0.3
N_FIT, N_GRID, N_SEARCH = 200000, 40000, 20000
BOUND_T = (5.0, 15.0, 8.0)          # um around the start (x, y, z)
BOUND_R = 2.0                       # deg
BOUND_S = 15.0                      # z-from-y shear, um per 100 um
Z_STARTS = (-4.0, 0.0, 4.0)
Y_SEARCH_A = (-10.0, 100.0)         # protocol A: y search around the metadata y0
Y_PROFILE_B = (-40.0, 40.0)         # protocol B: wide y profile (diagnostic only; the start stays the metadata)
CROP_MARGIN_UM = 40.0
FIT_TILES = (4, 3)
PAD_XY, PAD_Z = 12, 25
TILES = (4, 3)
PLANE_DZ, PLANE_LAT, PLANE_STEP = 15, 8, 2
R_MIN = 0.2
K_SYN = 0.10
N_BOOT = 300
TOL_META = (3.0, 7.0, 6.0)
TOL_A, TOL_K = 1.5, 3.0
TOL_HOLDOUT = 1.0
TOL_FUNC = 3.0
FUNC_BLUR_UM = (1.0, 1.0, 2.0)      # anat1 -> func0 resolution (on top of the 1 um blur)

# LSP -> ANTs (LPS) direction, columns = axis directions (anatomical_orientation orientation_utils.py:53-59, 94-97)
_LPS = {"R": (1, 0, 0), "L": (-1, 0, 0), "A": (0, 1, 0), "P": (0, -1, 0), "I": (0, 0, 1), "S": (0, 0, -1)}
ORIENT = "LSP"


def direction(orientation=ORIENT):
    return np.array([_LPS[c] for c in orientation], float).T


# ----------------------------------------------------------------------------------------------- ANTs transforms
def read_affine(path):
    """s42_15:166-174: ANTs AffineTransform -> homogeneous 4x4 (x' = A (x - c) + c + t), fixed physical -> moving."""
    import ants
    tx = ants.read_transform(str(path))
    p, c = np.asarray(tx.parameters), np.asarray(tx.fixed_parameters)
    A = p[:9].reshape(3, 3)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = A, c + p[9:] - A @ c
    return M


def write_affine(M, path):
    """s42_15:177-183."""
    import ants
    tx = ants.create_ants_transform(transform_type="AffineTransform", dimension=3)
    tx.set_parameters(np.concatenate([M[:3, :3].ravel(), M[:3, 3]]))
    tx.set_fixed_parameters(np.zeros(3))
    ants.write_transform(tx, str(path))


# ----------------------------------------------------------------------------------------------- image helpers
def lcn(I, m, sp, s_um=LCN_UM):
    """s42_15:287-295 (= s42_14b.lcn): local contrast normalisation inside mask m (normalised convolution)."""
    sig = [s_um / s for s in sp]
    mf = np.asarray(m, np.float32)
    w = gaussian_filter(mf, sig) + 1e-6
    mu = gaussian_filter(I * mf, sig) / w
    dev = (I - mu) * mf
    sd = np.sqrt(gaussian_filter(dev * dev, sig) / w)
    return np.where(m, (I - mu) / (sd + 1e-6 * float(np.mean(sd[m]))), 0).astype(np.float32)


def blur(v, sp, s_um=BLUR_UM, mode="nearest"):
    """s42_15:298-300."""
    s = np.broadcast_to(np.asarray(s_um, float), (3,))
    return gaussian_filter(np.asarray(v, np.float32), [a / b for a, b in zip(s, sp)], mode=mode)


def plane_norm(v):
    """s42_15:303-309."""
    out = np.empty(v.shape, np.float32)
    for k in range(v.shape[2]):
        p = v[:, :, k]
        med = float(np.median(p[p > 0])) if (p > 0).sum() > 100 else 0.0
        out[:, :, k] = p / med if med > 0 else 0.0
    return out


def zstretch(vol, zc, k):
    """s42_15:312-321: out[..., v] = vol at z = zc + (1 + k)(v - zc)."""
    Z = vol.shape[2]
    src = zc + (1 + k) * (np.arange(Z) - zc)
    z0 = np.floor(src).astype(int)
    w = (src - z0).astype(np.float32)
    out = np.zeros(vol.shape, np.float32)
    for v in np.where((z0 >= 0) & (z0 + 1 <= Z - 1))[0]:
        out[:, :, v] = (1 - w[v]) * vol[:, :, z0[v]] + w[v] * vol[:, :, z0[v] + 1]
    return out


def _window_sum2(a, w):
    """s42_15:324-329."""
    c = np.pad(a, ((1, 0), (1, 0), (0, 0))).cumsum(0).cumsum(1)
    X, Y = a.shape[0] - w[0] + 1, a.shape[1] - w[1] + 1
    i, j = w
    return c[i:i + X, j:j + Y] - c[:X, j:j + Y] - c[i:i + X, :Y] + c[:X, :Y]


def _inside_rect(m):
    """s42_15:332-344."""
    xs, ys = np.where(m.any(1))[0], np.where(m.any(0))[0]
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs[0], xs[-1] + 1, ys[0], ys[-1] + 1
    for _ in range(60):
        if x1 - x0 < 20 or y1 - y0 < 20:
            return None
        if m[x0:x1, y0:y1].all():
            return x0, x1, y0, y1
        x0, x1, y0, y1 = x0 + 1, x1 - 1, y0 + 1, y1 - 1
    return None


def plane_profile(a0img, a1img, inner, sp, lo, meta, tiles=TILES, max_dz=PLANE_DZ, lat_px=PLANE_LAT, step=PLANE_STEP):
    """s42_15:347-397 (= s42_14b.plane_profile, P_lcn): per plane v, NCC of the anat0 plane region against anat1 planes
    v + delta at every lateral offset within +-lat_px; delta* = depth shift (um) that moves anat0 onto anat1."""
    from scipy import fft as sfft
    cov = inner.sum(axis=(0, 1))
    planes = [v for v in range(inner.shape[2]) if cov[v] >= 0.9 * cov.max() and v - max_dz >= 0 and v + max_dz < inner.shape[2]][::step]
    D = np.arange(-max_dz, max_dz + 1)
    p = lat_px
    rows = []
    for v in planes:
        rect = _inside_rect(inner[:, :, v])
        if rect is None:
            continue
        x0, x1, y0, y1 = rect
        if tiles is not None:
            xe = np.linspace(x0, x1, tiles[0] + 1).round().astype(int)
            ye = np.linspace(y0, y1, tiles[1] + 1).round().astype(int)
        regs = [(-1, -1, x0, x1, y0, y1)] + ([] if tiles is None else
                                            [(i, j, xe[i], xe[i + 1], ye[j], ye[j + 1]) for i in range(tiles[0]) for j in range(tiles[1])])
        for i, j, a, b, c, e in regs:
            if a - p < 0 or c - p < 0 or b + p > a1img.shape[0] or e + p > a1img.shape[1]:
                continue
            T = np.asarray(a0img[a:b, c:e, v], np.float32)
            Bs = np.asarray(a1img[a - p:b + p, c - p:e + p, v - max_dz:v + max_dz + 1], np.float32)
            Tt = T - T.mean()
            ssd = float((Tt.astype(np.float64) ** 2).sum())
            if ssd == 0:
                continue
            s = [sfft.next_fast_len(n, real=True) for n in Bs.shape[:2]]
            xc = sfft.irfftn(np.conj(sfft.rfftn(Tt, s))[:, :, None] * sfft.rfftn(Bs, s, axes=(0, 1)), s, axes=(0, 1))
            xc = xc[:2 * p + 1, :2 * p + 1]
            B64 = Bs.astype(np.float64)
            s1, s2 = _window_sum2(B64, T.shape), _window_sum2(B64 * B64, T.shape)
            den = np.sqrt(np.maximum((s2 - s1 * s1 / T.size) * ssd, 1e-30))
            M = xc / den
            flat = M.reshape(-1, M.shape[2])
            r = flat.max(0)
            k = int(np.argmax(r))
            border = k == 0 or k == len(D) - 1
            sub = float(D[k])
            if not border:
                den_ = r[k - 1] - 2 * r[k] + r[k + 1]
                sub += 0.5 * (r[k - 1] - r[k + 1]) / den_ if den_ < 0 else 0.0
            li = np.unravel_index(int(np.argmax(M[:, :, k])), M.shape[:2])
            row = dict(meta)
            row.update(tile_x=i, tile_y=j, v=v, x_um=((a + b - 1) / 2 + lo[0]) * sp[0],
                       y_um=((c + e - 1) / 2 + lo[1]) * sp[1], z_um=(v + lo[2]) * sp[2], dz_um=sub * sp[2],
                       dx_um=(li[0] - p) * sp[0], dy_um=(li[1] - p) * sp[1],
                       lat_border=bool(li[0] in (0, 2 * p) or li[1] in (0, 2 * p)), r0=float(M[p, p, max_dz]),
                       r_peak=float(r[k]), border=border, ok=not border)
            rows.append(row)
    return rows


# ----------------------------------------------------------------------------------------------- transform algebra
def rot(rx, ry, rz):
    """s42_15:401-402."""
    return Rotation.from_euler("xyz", [rx, ry, rz], degrees=True).as_matrix()


def Ab_from(p, start, c0):
    """s42_15:405-414: parameters (t 3 um, r 3 deg[, s um/100 um]) -> u = A q + b."""
    p = np.asarray(p, float)
    R = rot(*p[3:6])
    S = np.eye(3)
    if len(p) > 6:
        S[2, 1] = p[6] / 100.0
    A = S @ R
    b = np.asarray(c0) + np.asarray(start) + p[:3] - A @ np.asarray(c0)
    return A, b


def mat_from_Ab(A, b, o_a0, Dm):
    """s42_15:417-423: u = A q + b -> 4x4 anat1 physical -> anat0 physical (anat0 at origin o_a0)."""
    Ai = np.linalg.inv(A)
    M = np.eye(4)
    M[:3, :3] = Dm @ Ai @ Dm.T
    M[:3, 3] = np.asarray(o_a0) - Dm @ Ai @ b
    return M


def Ab_from_mat(M, o_a0, Dm):
    """s42_15:426-431: inverse of mat_from_Ab."""
    L, t = M[:3, :3], M[:3, 3]
    Ai = Dm.T @ L @ Dm
    A = np.linalg.inv(Ai)
    return A, -A @ (Dm.T @ (t - np.asarray(o_a0)))


def decompose(A):
    """s42_15:434-439."""
    U, s, Vt = np.linalg.svd(A)
    Rm = U @ Vt
    return dict(euler_deg=Rotation.from_matrix(Rm).as_euler("xyz", degrees=True).tolist(),
                shear_zy_per100=float(100 * (A @ np.linalg.inv(Rm))[2, 1]), singular_values=s.tolist())


# ----------------------------------------------------------------------------------------------- fit
class Problem:
    """s42_15:443-512: fixed anat0 LCN values at mask points q (index-um); moving anat1 LCN crop (lo_um, spacing)."""

    def __init__(self, F, Q, L1, lo_um, sp1, c0):
        self.F, self.Q, self.L1, self.lo_um, self.sp1, self.c0 = F, Q, L1, np.asarray(lo_um), np.asarray(sp1), c0
        self._grid_cache = {}

    def sample(self, U, L=None):
        idx = (U - self.lo_um) / self.sp1
        return map_coordinates(self.L1 if L is None else L, idx.T, order=1, mode="constant", cval=np.nan)

    def ncc(self, sel, A, b):
        m = self.sample(self.Q[sel] @ A.T + b)
        ok = np.isfinite(m)
        if ok.mean() < 0.98:
            return -1.0 + ok.mean()
        a, m = self.F[sel][ok], m[ok]
        a, m = a - a.mean(), m - m.mean()
        return float(a @ m / np.sqrt((a @ a) * (m @ m)))

    def grid(self, sel, start, xs, ys, zs):
        Q, F = self.Q[sel], self.F[sel]
        Fc = F - F.mean()
        out = np.full((len(xs), len(ys), len(zs)), np.nan)
        base = Q + np.asarray(start)
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                for k, z in enumerate(zs):
                    m = self.sample(base + [x, y, z])
                    ok = np.isfinite(m)
                    if ok.mean() < 0.98:
                        continue
                    mm = m[ok] - m[ok].mean()
                    a = Fc[ok] - Fc[ok].mean()
                    out[i, j, k] = a @ mm / np.sqrt((a @ a) * (mm @ mm))
        return out

    def fit(self, sel_fit, sel_grid, start, shear=False, extra_starts=()):
        xs = np.arange(-BOUND_T[0], BOUND_T[0] + 0.1, 1.0)
        ys = np.arange(-BOUND_T[1], BOUND_T[1] + 0.1, 1.0)
        zs = np.arange(-BOUND_T[2], BOUND_T[2] + 0.1, 1.0)
        key = (len(sel_grid), int(sel_grid.sum()), tuple(np.round(start, 6)))
        if key not in self._grid_cache:
            self._grid_cache[key] = self.grid(sel_grid, start, xs, ys, zs)
        G = self._grid_cache[key]
        gi = np.unravel_index(int(np.nanargmax(G)), G.shape)
        gbest = np.array([xs[gi[0]], ys[gi[1]], zs[gi[2]]])
        nb = 7 if shear else 6
        bounds = [(-BOUND_T[0], BOUND_T[0]), (-BOUND_T[1], BOUND_T[1]), (-BOUND_T[2], BOUND_T[2])] + \
                 [(-BOUND_R, BOUND_R)] * 3 + ([(-BOUND_S, BOUND_S)] if shear else [])
        starts = [np.r_[gbest, np.zeros(nb - 3)]] + [np.r_[0.0, 0.0, z, np.zeros(nb - 3)] for z in Z_STARTS]
        starts += [np.r_[np.asarray(e, float), np.zeros(max(nb - len(e), 0))][:nb] for e in extra_starts]
        cost = lambda p: -self.ncc(sel_fit, *Ab_from(p, start, self.c0))
        res = []
        for s0 in starts:
            s0 = np.clip(s0, [b[0] for b in bounds], [b[1] for b in bounds])
            r = minimize(cost, s0, method="Powell", bounds=bounds, options=dict(xtol=1e-2, ftol=1e-7, maxfev=6000))
            res.append(dict(start=s0.tolist(), p=r.x.tolist(), ncc=float(-r.fun), nfev=int(r.nfev)))
        best = max(res, key=lambda d: d["ncc"])
        p = np.asarray(best["p"])
        hit = [bool(abs(v) >= 0.98 * b[1]) for v, b in zip(p, bounds)]
        near = [np.asarray(d["p"]) for d in res if d["ncc"] >= best["ncc"] - 0.002]
        spread = (np.ptp(np.array(near), axis=0).tolist() if len(near) > 1 else [0.0] * nb)
        return dict(p=p.tolist(), ncc=best["ncc"], bound_hit=hit, any_bound_hit=bool(any(hit)), starts=res,
                    near_best_spread=spread, grid_best=gbest.tolist(), grid_best_ncc=float(np.nanmax(G)),
                    grid_z_profile=dict(z=zs.tolist(), r=np.nanmax(G, axis=(0, 1)).tolist()),
                    grid_y_profile=dict(y=ys.tolist(), r=np.nanmax(G, axis=(0, 2)).tolist()))


def y_profile(P, sel, start, y_range):
    """s42_15:515-524."""
    ys = np.arange(y_range[0], y_range[1] + 0.1, 1.0)
    G = P.grid(sel, start, np.arange(-4.0, 4.1, 2.0), ys, np.arange(-8.0, 8.1, 2.0))
    r = np.nanmax(G, axis=(0, 2))
    k = int(np.nanargmax(r))
    far = np.abs(ys - ys[k]) > 10
    second = float(np.nanmax(r[far])) if far.any() else np.nan
    return dict(y=ys.tolist(), r=r.tolist(), peak_y=float(ys[k]), peak_r=float(r[k]), second_r_outside_10um=second,
                dominance=float(r[k] - second), on_border=bool(k in (0, len(ys) - 1)))


# ----------------------------------------------------------------------------------------------- depth maps
class ValFrame:
    """s42_15:528-571: anat0's grid extended by PAD_XY / PAD_Z; anat1 resampled into it through a hop."""

    def __init__(self, a0, sp0, A1b, lo1_um, sp1):
        self.sp0 = np.asarray(sp0, float)
        self.sh0 = np.array(a0.shape)
        self.pad = np.array([PAD_XY, PAD_XY, PAD_Z])
        self.shape = tuple(self.sh0 + 2 * self.pad)
        self.lo = -self.pad
        sl = tuple(slice(p, p + n) for p, n in zip(self.pad, self.sh0))
        sup = np.zeros(self.shape, bool)
        sup[sl] = True
        self.inner = binary_erosion(sup, iterations=1)
        self.sl = sl
        self.A1b, self.lo1_um, self.sp1 = A1b, np.asarray(lo1_um), np.asarray(sp1)
        ii = [np.arange(n) for n in self.shape]
        self.q_axes = [(ax - p) * s for ax, p, s in zip(ii, self.pad, self.sp0)]
        self.zc = (self.sh0[2] - 1) / 2 + self.pad[2]
        self.last_nan = 0

    def a1_through(self, A, b, src=None):
        src = self.A1b if src is None else src
        out = np.empty(self.shape, np.float32)
        qx, qy = np.meshgrid(self.q_axes[0], self.q_axes[1], indexing="ij")
        nan = 0
        for k, qz in enumerate(self.q_axes[2]):
            Q = np.stack([qx.ravel(), qy.ravel(), np.full(qx.size, qz)], 1)
            U = Q @ A.T + b
            idx = ((U - self.lo1_um) / self.sp1).T
            v = map_coordinates(src, idx, order=1, mode="constant", cval=np.nan).reshape(qx.shape)
            nan += int(np.isnan(v[self.pad[0]:-self.pad[0], self.pad[1]:-self.pad[1]]).sum())
            out[:, :, k] = np.nan_to_num(v, nan=0.0)
        self.last_nan = nan
        return out

    def place_a0(self, a0b):
        out = np.zeros(self.shape, np.float32)
        out[self.sl] = a0b
        return out

    def profile(self, a0b_ext, a1r, name, tiles=TILES):
        a0L = lcn(a0b_ext, self.inner, self.sp0)
        a1L = lcn(a1r, np.ones(self.shape, bool), self.sp0)
        return plane_profile(a0L, a1L, self.inner, self.sp0, self.lo, dict(variant=name), tiles=tiles)


def depth_fit(rows, c0, model="tiles", rng=None, n_boot=N_BOOT):
    """s42_15:574-606: dz = a + k d (+ tx x + ty y); d, x, y in 100 um about the anat0 centre c0."""
    import pandas as pd
    df = pd.DataFrame(rows)
    if df.empty:
        return dict(n=0)
    df = df[df.ok & ~df.lat_border & (df.r_peak >= R_MIN)]
    df = df[df.tile_x >= 0] if model == "tiles" else df[df.tile_x < 0]
    if len(df) < 8:
        return dict(n=int(len(df)))
    d = (df.z_um.to_numpy() - c0[2]) / 100
    X = np.c_[np.ones(len(df)), d]
    names = ["a_um", "k_pct"]
    if model == "tiles":
        X = np.c_[X, (df.x_um.to_numpy() - c0[0]) / 100, (df.y_um.to_numpy() - c0[1]) / 100]
        names += ["tx_um_per100", "ty_um_per100"]
    y = df.dz_um.to_numpy()
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    rng = np.random.default_rng(0) if rng is None else rng
    blocks = np.floor(df.z_um.to_numpy() / 10.0).astype(int)
    ub = np.unique(blocks)
    bs = []
    for _ in range(n_boot):
        pick = rng.choice(ub, len(ub), replace=True)
        ix = np.concatenate([np.where(blocks == u)[0] for u in pick])
        if len(ix) > X.shape[1] + 2:
            bs.append(np.linalg.lstsq(X[ix], y[ix], rcond=None)[0])
    se = np.std(np.array(bs), axis=0) if bs else np.full(len(beta), np.nan)
    res = y - X @ beta
    out = dict(n=int(len(df)), resid_sd_um=float(np.std(res)), median_r_peak=float(df.r_peak.median()))
    for nm, b_, s_ in zip(names, beta, se):
        out[nm], out[nm + "_se"] = float(b_), float(s_)
    return out


def calib_sigma(P, Q, A):
    """s42_15:609-624."""
    pa, qa, pp, qq, pq, aa = P @ A, Q @ A, P @ P, Q @ Q, P @ Q, A @ A
    r = lambda s: (pa + s * qa) / np.sqrt((pp + 2 * s * pq + s * s * qq) * aa)

    def solve(target):
        if r(0.0) <= target:
            return 0.0
        lo_, hi_ = 0.0, 1.0
        while r(hi_) > target:
            hi_ *= 2
        for _ in range(60):
            mid = (lo_ + hi_) / 2
            lo_, hi_ = (mid, hi_) if r(mid) > target else (lo_, mid)
        return float(hi_)
    return solve, float(r(0.0))


# ----------------------------------------------------------------------------------------------- func0 consistency
def func0_check(f1, spf, f2a, A, b, ref, sp_ref):
    """s42_15:641-681. Residual translation (reference um) that moves the chain's func0 placement onto the reference
    image (func0 FIXED, edge-free). PORT: the func0 mean and the func0 index-um -> anat0 index-um map f2a are passed in
    (David builds f2a from the 4.1 placement origins + 4.1 f2a0_affine.mat, :628-638, which are not available here),
    and the reference image is a parameter (anat1 in David's check)."""
    spf = np.asarray(spf, float)
    sp1 = np.asarray(sp_ref, float)
    fb = blur(plane_norm(f1), spf)
    fL = lcn(fb, np.ones(f1.shape, bool), spf)
    m = np.zeros(f1.shape, bool)
    m[2:-2, 2:-2, 1:-1] = True
    idx = np.argwhere(m)
    U = f2a(idx * spf) @ A.T + b
    Fv = fL[m]
    q_fc = np.array([(f1.shape[0] - 1) / 2 * spf[0], (f1.shape[1] - 1) / 2 * spf[1], 0.0])   # func0 plane 0, FOV centre
    u_fc = f2a(q_fc) @ A.T + b
    lo = np.floor((U.min(0) - 25) / sp1).astype(int)
    hi = np.ceil((U.max(0) + 25) / sp1).astype(int) + 1
    lo, hi = np.maximum(lo, 0), np.minimum(hi, ref.shape)
    crop = ref[tuple(slice(x, y) for x, y in zip(lo, hi))]
    a1f = blur(plane_norm(crop), sp1, s_um=np.sqrt(np.square(FUNC_BLUR_UM) + BLUR_UM ** 2))
    a1L = lcn(a1f, np.ones(a1f.shape, bool), sp1)
    lo_um = lo * sp1

    def ncc(d):
        mm = map_coordinates(a1L, ((U + d - lo_um) / sp1).T, order=1, mode="constant", cval=np.nan)
        ok = np.isfinite(mm)
        if ok.mean() < 0.98:
            return -1.0
        a, mm = Fv[ok] - Fv[ok].mean(), mm[ok] - mm[ok].mean()
        return float(a @ mm / np.sqrt((a @ a) * (mm @ mm)))
    xs, zs = np.arange(-6.0, 6.1, 1.0), np.arange(-12.0, 12.1, 1.0)
    G = np.array([[[ncc(np.array([x, y, z])) for z in zs] for y in xs] for x in xs])
    gi = np.unravel_index(int(np.argmax(G)), G.shape)
    g0 = np.array([xs[gi[0]], xs[gi[1]], zs[gi[2]]])
    r = minimize(lambda d: -ncc(d), g0, method="Powell", bounds=[(-8, 8), (-8, 8), (-15, 15)],
                 options=dict(xtol=1e-3, ftol=1e-7))
    zprof = G.max(axis=(0, 1))
    return dict(residual_um=r.x.tolist(), ncc=float(-r.fun), ncc_at_chain=float(ncc(np.zeros(3))),
                grid_best=g0.tolist(), on_grid_border=bool(any(gi[i] in (0, G.shape[i] - 1) for i in range(3))),
                z_profile=dict(z=zs.tolist(), r=zprof.tolist()),
                n_valid_grid=int((G > -1).sum()), n_grid=int(G.size),
                plane0_centre_chain_um=u_fc[0].tolist(), plane0_centre_image_um=(u_fc[0] + r.x).tolist(),
                plane0_centre_in_anat0_um=f2a(q_fc)[0].tolist(), plane0_centre_func_um=q_fc.tolist())


# ----------------------------------------------------------------------------------------------- convention check
def ants_check(a0, sp0, o_a0, Dm, A, b, mat_path, log):
    """s42_15:685-706: the written .mat applied by ANTs vs our own u = A q + b, on a 2 um grid over anat0's footprint."""
    import ants
    corners = np.array([[i, j, k] for i in (0, a0.shape[0] - 1) for j in (0, a0.shape[1] - 1) for k in (0, a0.shape[2] - 1)]) * sp0
    U = corners @ A.T + b
    sp_r = np.array([2.0, 2.0, 2.0])
    lo = U.min(0) - 6
    n = np.ceil((U.max(0) + 6 - lo) / sp_r).astype(int)
    ref = ants.from_numpy(np.zeros(tuple(n), np.float32), spacing=tuple(sp_r), origin=tuple(Dm @ lo), direction=Dm)
    mov = ants.from_numpy(np.ascontiguousarray(a0, np.float32), spacing=tuple(sp0), origin=tuple(o_a0), direction=Dm)
    w_ants = ants.apply_transforms(ref, mov, [str(mat_path)], interpolator="linear").numpy()
    g = np.stack(np.meshgrid(*[lo[i] + np.arange(n[i]) * sp_r[i] for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    q = (g - b) @ np.linalg.inv(A).T
    w_own = map_coordinates(np.asarray(a0, np.float32), (q / sp0).T, order=1, mode="constant", cval=0.0).reshape(tuple(n))
    inside = np.all((q >= sp0) & (q <= (np.array(a0.shape) - 2) * sp0), axis=1).reshape(tuple(n))
    rel = float(np.abs(w_ants - w_own)[inside].max() / np.percentile(a0, 99))
    corr = float(np.corrcoef(w_ants[inside], w_own[inside])[0, 1])
    ok = rel < 0.02 and corr > 0.9999
    log("  ANTs convention check ({}): corr {:.6f}, max |diff| / p99 {:.4f} -> {}".format(
        mat_path.name, corr, rel, "ok" if ok else "FAIL"))
    if not ok:
        raise AssertionError("ANTs convention check failed for {}".format(mat_path))
    return dict(corr=corr, max_rel_diff=rel, n_inside=int(inside.sum()))
