"""Point maps of the published BIFROST bridge thresholded_FDA -> JRC2018F (thresholded_FDA_to_JRC2018_female.h5).

Re-implementation of `bifrost transform` (bifrost/cli/apply_transform.py), checked against the official tool to
~1e-4 um on a subsampled copy and against a full-resolution streaming evaluation to median 0.006 um (max 0.34 um)
with the 2x-subsampled in-memory fields used here (jrc_bridge_work/bifrost_verify/).

Frames: JRC2018F and FDA rasters both 0.38 um, origin 0, identity direction; physical = 0.38 * index (um).
Forward (JRC point p -> FDA point x), the direction `bifrost transform` pulls FDA images with:
    x = A1(A2(W(S(p))))
    S(p) = p + s(p)   SynthMorph, voxel-unit displacement stored on the TRANSPOSED grid (479, 768, 1652, 3)
    W(q) = q + u(q)   ANTs SyN forward warp (/syn/forward_warp, um)
    A2 = /syn/affine, A1 = /affine (ITK: y = M (x - c) + c + t)
Lobe mask on: where the FDA-space /synthmorph_mask is > 0 at the affine+SyN point, SynthMorph is skipped
    x = A1(A2(W(p)))   (what register.py intends; the published apply_transform.py reads /lobe_mask instead, so the
    official tool silently skips the mask: see docs/refs/bifrost_cli.md).
Inverse (FDA point x -> JRC point p): exact affine inverses, /syn/inverse_warp, and a damped-Newton inverse of S
(no stored inverse; plain fixed-point iteration diverges where |grad s| > 1). With the lobe mask on, points whose FDA
location is inside the mask skip S^-1, which is consistent with the forward rule.
"""
import h5py
import numpy as np
from scipy import ndimage as ndi

SP = 0.38


def _affine(f, name):
    p = f[f"{name}/parameters"][:]
    return p[:9].reshape(3, 3), f[f"{name}/fixed_parameters"][:], p[9:]


def _aff(a, x):
    M, c, t = a
    return (x - c) @ M.T + c + t


def _aff_inv(a, y):
    M, c, t = a
    return (y - c - t) @ np.linalg.inv(M).T + c


class _Field:
    """Subsampled in-memory copy of an h5 field (step), trilinear sampling at full-res voxel coordinates."""

    def __init__(self, ds, step, slab):
        parts = []
        for a in range(0, ds.shape[0], slab):
            blk = ds[a:min(a + slab, ds.shape[0])]
            if blk.ndim == 3:
                blk = blk[..., None]
            parts.append(blk[::step, ::step, ::step].astype(np.float32))
        self.arr = np.concatenate(parts, 0)
        self.step = step

    def __call__(self, vox, order=1):
        c = (vox / self.step).T
        return np.stack([ndi.map_coordinates(self.arr[..., k], c, order=order, mode="nearest", prefilter=False)
                         for k in range(self.arr.shape[3])], 1).astype(np.float64)


class BifrostMap:
    def __init__(self, h5_path, step=2):
        with h5py.File(h5_path, "r") as f:
            self.A1, self.A2 = _affine(f, "affine"), _affine(f, "syn/affine")
            self.SM = _Field(f["synthmorph"], step, 60)
            self.FW = _Field(f["syn/forward_warp"], step, 104)
            self.IW = _Field(f["syn/inverse_warp"], step, 104)
            self.MASK = _Field(f["synthmorph_mask"], step, 104)

    # SynthMorph in JRC voxel units (field components along the transposed axes)
    def _S(self, pv):
        return pv + self.SM(pv[:, ::-1])[:, ::-1]

    def _jac_S(self, pv, h=0.5):
        J = np.empty((len(pv), 3, 3))
        for a in range(3):
            e = np.zeros(3)
            e[a] = h
            J[:, :, a] = (self._S(pv + e) - self._S(pv - e)) / (2 * h)
        return J

    def _inv_S(self, qv, iters=40, tol_um=1e-4):
        pv = qv - self.SM(qv[:, ::-1])[:, ::-1]
        res = self._S(pv) - qv
        rn = np.linalg.norm(res, axis=1)
        act = np.where(rn * SP > tol_um)[0]
        for _ in range(iters):
            if len(act) == 0:
                break
            J = self._jac_S(pv[act])
            ok = np.linalg.det(J) > 1e-3
            dp = 0.5 * res[act]
            dp[ok] = np.linalg.solve(J[ok], res[act][ok][..., None])[..., 0]
            t = np.ones(len(act))
            todo = np.arange(len(act))
            for _ in range(8):
                cand = pv[act[todo]] - t[todo, None] * dp[todo]
                rc = self._S(cand) - qv[act[todo]]
                better = np.linalg.norm(rc, axis=1) < rn[act[todo]]
                g = act[todo[better]]
                pv[g], res[g], rn[g] = cand[better], rc[better], np.linalg.norm(rc[better], axis=1)
                todo = todo[~better]
                if len(todo) == 0:
                    break
                t[todo] *= 0.5
            act = act[rn[act] * SP > tol_um]
        return pv, rn * SP

    def _nosm(self, p):
        return _aff(self.A1, _aff(self.A2, p + self.FW(p / SP)))

    def in_lobe_mask(self, x):
        return self.MASK(x / SP, order=0)[:, 0] > 0

    def forward(self, p, lobe_mask=True):
        """JRC points (N,3 um) -> FDA points (um)."""
        q = self._S(p / SP) * SP
        x = self._nosm(q)
        if lobe_mask:
            x0 = self._nosm(p)
            m = self.in_lobe_mask(x0)
            x[m] = x0[m]
        return x

    def inverse(self, x, lobe_mask=True, chunk=2_000_000):
        """FDA points (N,3 um) -> JRC points (um); returns (p, SynthMorph-inverse residual um)."""
        out = np.empty_like(x)
        resid = np.zeros(len(x))
        for a in range(0, len(x), chunk):
            xs = x[a:a + chunk]
            w = _aff_inv(self.A2, _aff_inv(self.A1, xs))
            q = w + self.IW(w / SP)
            pv, r = self._inv_S(q / SP)
            p = pv * SP
            if lobe_mask:
                m = self.in_lobe_mask(xs)
                p[m] = q[m]
                r[m] = 0.0
            out[a:a + chunk], resid[a:a + chunk] = p, r
        return out, resid
