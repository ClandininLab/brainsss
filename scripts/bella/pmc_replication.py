"""Reproduce Brezovec et al. 2023 pre-motor center (PMC) left-minus-right turn result
from her saved supercluster signals, following her published code:

  refs/brezovec_volition_2023/predict_turn_direction.py   (P)
  refs/brezovec_volition_2023/significance_across_time.py (S)

Usage (from anywhere; nothing is read from or written into the repo):
  python scripts/bella/pmc_replication.py [<data_dir>] [--out <dir>] [--seed 0]

<data_dir> defaults to ~/Projects/brainsss/bella_replication (git-excluded; holds Bella's data,
never committed). It must contain cluster_pca/20221202_SC_signals.npy,
cluster_pca/20221130_pca_clsuters_in_luke_OG.npy and fly_NNN/{func_0/fictrac,
func_0/imaging/timestamps.h5, warp/20201220_warped_z_depth.nii} for her 9 flies.

Outputs (in --out, default <data_dir>/out):
  fig_a_pmc_sets.png   Ext Fig 9c-style curve, both PMC sets, as published + shared scale
  fig_b_pairs.png      same for each cluster pair separately (shared scale)
  summary_c.txt        assumptions + one-number summary of the early window, per-fly signs
  summary_c.csv        the same table, machine-readable
"""
import argparse
import importlib.util
import os
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import scipy.signal
import scipy.stats

REPO = Path(__file__).resolve().parents[2]          # scripts/bella/ -> repo root (for brainsss/)
DEFAULT_DATA = Path('~/Projects/brainsss/bella_replication')

# ---------------------------------------------------------------- constants (hers)
FLIES = ['fly_087', 'fly_089', 'fly_094', 'fly_097', 'fly_098',
         'fly_099', 'fly_100', 'fly_101', 'fly_105']                 # P:14
N_FLY, N_VOL, N_SC = 9, 3384, 501                                    # P:8
TURN_THRESH = 200                                                     # P:62, deg/s
PK_LO, PK_HI = 2000, 88000                                            # P:77, P:81 (fictrac samples)
HALF = 60                                                             # P:117, neural volumes
BEH_HALF = 1500                                                       # P:160, fictrac samples
SORT_WIN = (800, 1450)                                                # P:192-193, -14..-1 s
EARLY = (32, 57)                                                      # P:213-215
N_STILL = 27                                                          # P:206
N_BOOT, N_BOOT_ALL = 10000, 1000                                      # P:218, P:222
EXPECTED = {'L': 1362, 'R': 2424}                                     # P:223-224

PMC_SETS = {'published P:126 (57,77,185)': [57, 77, 185],
            'Bella note (77,185,227)': [77, 185, 227]}
PAIRS = [57, 77, 185, 227]
PARTNER = 250                                                         # P:140

ASSUMPTIONS = f"""\
ASSUMPTIONS (her code leaves these undefined or ambiguous)
 1. final_flies (P:164, undefined)       -> range(9), all flies, same order as P:14.
 2. n (P:228, undefined)                 -> {N_STILL}: the 'stillest' subset draws from the
                                            {N_STILL} lowest-movement bouts (bouts_filtered[:n]).
 3. supercluster_signals_fly_std (S:109) -> not used; S's _std traces are not needed for (a)-(c).
 4. Ps never filled in S:141-143        -> we report the p of ttest_ind(L, R) she computes at S:141.
 5. Normalisation: P uses raw SC_signals. 'As published' (Ext Fig 9c) divides each turn
    direction's contrast by its own sd (20230328 notebook cell 39, known only via
    refs/whole_brain_imaging_2/reproduce_Bellas_results/20260901_reproduce_extfig9.py:69-81).
    'Shared scale' divides L and R by one sd (of both pooled). Signs and p-values are unaffected.
 6. Bootstrap: numpy RNG with a fixed seed (she used unseeded random.choices). Accuracy uses
    her active rule (P:249-252): mean(P(L>0), P(R<0)). Her commented IPS rule for the early
    window (P:245-246) is mean(P(L<0), P(R>0)) = 1 - acc (bar exact zeros).
 7. Early window = bins {EARLY[0]}:{EARLY[1]} (P:213-215) = about -14.9 to -1.6 s (bin edges).
    Stillness ranking = fictrac samples {SORT_WIN[0]}:{SORT_WIN[1]} = -14 to -1 s (P:192 says -15).
 8. Time axis = bin centres: bin 60 covers [0, T) after the peak, centre +T/2.
 9. 'lb' = ids 1-250, 'rb' = ids 251-500 (her naming, P:128-150). Anatomical side NOT checked here.
10. brainsss package import fails locally (pyfiglet missing): load_fictrac is loaded straight from
    brainsss/fictrac.py; load_timestamps is its h5 branch (utils.py:338-339), read inline.
11. fly_087 timestamps used for all flies, as she does (P:56-57).
"""


# ---------------------------------------------------------------- loaders
def _load_brainsss_fictrac():
    spec = importlib.util.spec_from_file_location("brainsss_fictrac",
                                                  REPO / "brainsss" / "fictrac.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_fictrac


def load_timestamps(directory):
    """brainsss.utils.load_timestamps, h5 branch (utils.py:338-339)."""
    with h5py.File(os.path.join(directory, 'timestamps.h5'), 'r') as hf:
        return hf['timestamps'][:]


def smooth_rotvel(fictrac_raw):
    sm = scipy.signal.savgol_filter(np.asarray(fictrac_raw['dRotLabZ']), 25, 3)   # P:50
    return sm * 180 / np.pi * 50                                                    # P:52


def find_turns(rotvel):
    out = {}
    for turn, scalar in zip(['L', 'R'], [1, -1]):                                  # P:68
        pks = scipy.signal.find_peaks(rotvel * scalar, height=TURN_THRESH)[0]
        pks = np.delete(pks, np.where(pks > PK_HI)[0])                             # P:77-78
        pks = np.delete(pks, np.where(pks < PK_LO)[0])                             # P:81-82
        out[turn] = pks
    return out


def original_z_depth(sc_map_flipped, z_corr, clusters):
    """P:26-33, restricted to the clusters we use."""
    zd = np.zeros((N_FLY, N_SC), dtype=int)
    for c in clusters:
        ind = np.where(sc_map_flipped == c)
        for f in range(N_FLY):
            zd[f, c] = int(np.median(z_corr[f][ind]))
    return zd


# ---------------------------------------------------------------- analysis helpers
def extract_traces(signals, zd, ts, peaks, clusters):
    """P:96-122. Returns {cluster: {'L': (n,120), 'R': (n,120)}}, plus fly index per bout."""
    fictrac_ts = np.arange(0, 30 * 60 * 1000, 20)                                  # P:55
    traces = {c: {'L': [], 'R': []} for c in clusters}
    fly_of = {'L': [], 'R': []}
    for f in range(N_FLY):
        for beh in ['L', 'R']:
            fly_of[beh] += [f] * len(peaks[f][beh])
    for c in clusters:
        for f in range(N_FLY):
            ts_c = ts[:, zd[f, c]]                                                 # P:104-105
            for beh in ['L', 'R']:
                for peak in fictrac_ts[peaks[f][beh]]:                             # P:109
                    mid = np.searchsorted(ts_c, peak)                              # P:115
                    tr = signals[f, mid - HALF:mid + HALF, c]                      # P:117
                    assert tr.shape == (2 * HALF,), (c, f, beh, mid)
                    traces[c][beh].append(tr)
        for beh in ['L', 'R']:
            traces[c][beh] = np.asarray(traces[c][beh])
    return traces, {b: np.asarray(v) for b, v in fly_of.items()}


def contrast(traces, ids):
    """P:129-153: mean over ids minus mean over their +250 partners, per direction."""
    out = {}
    for beh in ['L', 'R']:
        lb = np.mean([traces[c][beh] for c in ids], axis=0)
        rb = np.mean([traces[c + PARTNER][beh] for c in ids], axis=0)
        out[beh] = lb - rb
    return out


def stillness_order(rotvels, peaks):
    """P:164-198 with final_flies = range(9)."""
    beh = {'L': [], 'R': []}
    for f in range(N_FLY):
        for b in ['L', 'R']:
            for pk in peaks[f][b]:
                beh[b].append(rotvels[f][pk - BEH_HALF:pk + BEH_HALF])             # P:172
    order = {}
    for b in ['L', 'R']:
        arr = np.asarray(beh[b])
        amount = np.sum(np.abs(arr)[:, SORT_WIN[0]:SORT_WIN[1]], axis=1)           # P:196
        order[b] = np.argsort(amount)                                              # P:197
    return order


def bootstrap_acc(L, R, rng, n_draw_L, n_draw_R, n_bout):
    """P:218-252 'early' branch, LH rule. L, R are per-bout window means, already ordered."""
    iL = rng.integers(0, n_draw_L, size=(N_BOOT, n_bout))
    iR = rng.integers(0, n_draw_R, size=(N_BOOT, n_bout))
    acc = 0.5 * ((L[iL] > 0).mean(1) + (R[iR] < 0).mean(1))
    return acc.mean(), np.percentile(acc, [2.5, 97.5])


# ---------------------------------------------------------------- plotting
COL = {'L': ('#9fd8a6', '#0a7a1d'), 'R': ('#eaa3a3', '#a52a2a')}   # (all, stillest)


def plot_panel(ax, t, con, order, title):
    k = (t >= -15) & (t <= 5)
    for b in ['L', 'R']:
        for j, (sel, lab) in enumerate(((slice(None), 'all'),
                                        (order[b][:N_STILL], f'{N_STILL} stillest'))):
            x = con[b][sel][:, k]
            m = x.mean(0)
            se = x.std(0, ddof=1) / np.sqrt(len(x))
            c = COL[b][j]
            ax.fill_between(t[k], m - se, m + se, color=c, alpha=0.25, lw=0)
            ax.plot(t[k], m, color=c, lw=2 if j else 1.5,
                    label=f'{b} turns, {lab} (n={len(x)})')
    ax.axhline(0, color='k', ls=':', lw=1)
    ax.axvline(0, color='k', ls=':', lw=1)
    t0, t1 = (EARLY[0] - HALF) * T_VOL, (EARLY[1] - HALF) * T_VOL
    ax.axvspan(t0, t1, color='0.9', zorder=0)
    ax.set_xlim(-15, 5)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('time from turn peak (s)')
    ax.spines[['top', 'right']].set_visible(False)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data_dir', type=Path, nargs='?', default=DEFAULT_DATA,
                    help=f'folder with Bella\'s data (default {DEFAULT_DATA})')
    ap.add_argument('--out', type=Path, default=None,
                    help='output folder (default <data_dir>/out)')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    data = a.data_dir.expanduser().resolve()
    out = (a.out.expanduser().resolve() if a.out else data / 'out')
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    load_fictrac = _load_brainsss_fictrac()

    # signals (P:5-8)
    sig = np.load(data / 'cluster_pca' / '20221202_SC_signals.npy').T
    sig = np.reshape(sig, (N_FLY, N_VOL, N_SC))
    # z depth (P:16-33)
    z_corr = np.asarray([np.asarray(nib.load(str(data / f / 'warp' / '20201220_warped_z_depth.nii')).dataobj)
                         for f in FLIES])
    sc_map = np.load(data / 'cluster_pca' / '20221130_pca_clsuters_in_luke_OG.npy')[..., ::-1]  # P:23
    clusters = sorted(set(PAIRS) | {c + PARTNER for c in PAIRS})
    zd = original_z_depth(sc_map, z_corr, clusters)
    # behaviour (P:41-57)
    rotvels = [smooth_rotvel(load_fictrac(str(data / f / 'func_0' / 'fictrac'))) for f in FLIES]
    ts = load_timestamps(str(data / 'fly_087' / 'func_0' / 'imaging'))
    global T_VOL
    T_VOL = float(np.median(np.diff(ts[:, 0]))) / 1000.0
    t = (np.arange(2 * HALF) - HALF) * T_VOL + T_VOL / 2

    # turns + the gate
    peaks = [find_turns(rv) for rv in rotvels]
    n = {b: sum(len(p[b]) for p in peaks) for b in ['L', 'R']}
    assert n == EXPECTED, f'bout counts {n} != her {EXPECTED} (P:223-224)'
    print(f'bout counts OK: L={n["L"]} R={n["R"]}')

    traces, fly_of = extract_traces(sig, zd, ts, peaks, clusters)
    order = stillness_order(rotvels, peaks)

    contrasts = {name: contrast(traces, ids) for name, ids in PMC_SETS.items()}
    for c in PAIRS:
        contrasts[f'pair {c}-{c + PARTNER}'] = contrast(traces, [c])

    def shared(con):
        s = np.std(np.concatenate([con['L'], con['R']]))
        return {b: con[b] / s for b in con}

    # (a)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), sharex=True)
    for r, name in enumerate(PMC_SETS):
        con = contrasts[name]
        pub = {b: con[b] / np.std(con[b]) for b in con}
        plot_panel(axes[r, 0], t, pub, order, f'{name}\nas published (each direction / own sd)')
        plot_panel(axes[r, 1], t, shared(con), order, f'{name}\nshared scale (one sd for L and R)')
        axes[r, 0].set_ylabel('lb − rb, left minus right\n(z-units)')
    axes[0, 0].legend(fontsize=7, loc='upper left')
    fig.suptitle('(a) PMC left-minus-right brain around turns, mean ± SEM over bouts; '
                 'grey = early window', fontsize=11)
    fig.tight_layout()
    fig.savefig(out / 'fig_a_pmc_sets.png', dpi=150)
    plt.close(fig)

    # (b)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), sharex=True, sharey=True)
    for ax, c in zip(axes.ravel(), PAIRS):
        name = f'pair {c}-{c + PARTNER}'
        plot_panel(ax, t, shared(contrasts[name]), order, f'{name} (lb id {c}, rb id {c + PARTNER})')
    for ax in axes[:, 0]:
        ax.set_ylabel('id − partner (shared-scale z-units)')
    axes[0, 0].legend(fontsize=7, loc='upper left')
    fig.suptitle('(b) each PMC pair separately, mean ± SEM over bouts', fontsize=11)
    fig.tight_layout()
    fig.savefig(out / 'fig_b_pairs.png', dpi=150)
    plt.close(fig)

    # (c)
    rows = []
    for name, con in contrasts.items():
        s = np.std(np.concatenate([con['L'], con['R']]))
        W = {b: con[b][:, EARLY[0]:EARLY[1]].mean(1) for b in con}               # P:236-239
        for subset in ['all', f'{N_STILL} stillest']:
            if subset == 'all':
                L, R = W['L'], W['R']
                acc, ci = bootstrap_acc(L, R, rng, len(L), len(R), N_BOOT_ALL)  # P:221-224
            else:
                L, R = W['L'][order['L'][:N_STILL]], W['R'][order['R'][:N_STILL]]
                acc, ci = bootstrap_acc(L, R, rng, N_STILL, N_STILL, N_STILL)   # P:226-228
            tt, p = scipy.stats.ttest_ind(L, R)                                  # S:141
            row = dict(contrast=name, subset=subset, nL=len(L), nR=len(R),
                       meanL=L.mean() / s, meanR=R.mean() / s,
                       diff=(L.mean() - R.mean()) / s, t=tt, p=p,
                       acc=acc, acc_lo=ci[0], acc_hi=ci[1], signs='', n_pos='')
            if subset == 'all':
                sg = []
                for f in range(N_FLY):
                    lf, rf = W['L'][fly_of['L'] == f], W['R'][fly_of['R'] == f]
                    if len(lf) < 2 or len(rf) < 2:
                        sg.append('?')
                    else:
                        sg.append('+' if lf.mean() - rf.mean() > 0 else '-')
                row['signs'] = ''.join(sg)
                row['n_pos'] = f"{sg.count('+')}/{sum(x != '?' for x in sg)}"
            rows.append(row)

    per_fly_n = ' '.join(f"{f[-3:]}:{sum(fly_of['L'] == i)}/{sum(fly_of['R'] == i)}"
                         for i, f in enumerate(FLIES))
    hdr = (f"{ASSUMPTIONS}\n"
           f"Volume period T = {T_VOL * 1000:.1f} ms. Early window bins {EARLY[0]}:{EARLY[1]} = "
           f"{(EARLY[0] - HALF) * T_VOL:+.2f} to {(EARLY[1] - HALF) * T_VOL:+.2f} s (edges).\n"
           f"Bouts L={n['L']} R={n['R']} (asserted == her 1362/2424). Per fly L/R: {per_fly_n}\n"
           f"Cluster z-plane per fly (rows = id, cols = {', '.join(f[-3:] for f in FLIES)}):\n"
           + '\n'.join(f"  {c:3d}: {' '.join(f'{zd[f, c]:2d}' for f in range(N_FLY))}" for c in clusters)
           + "\n\n(c) EARLY-WINDOW SUMMARY (per-bout mean over the window; units = shared-scale z)\n"
             "  diff = mean(L-turn) - mean(R-turn) of the lb-minus-rb contrast; t,p = ttest_ind(L,R) as S:141\n"
             f"  acc = her bootstrap (LH rule, P:252), 95% range over {N_BOOT} draws; <0.5 means the IPS rule wins\n"
             "  signs = per-fly sign of diff, all bouts, order " + ' '.join(f[-3:] for f in FLIES)
           + " ('?' = <2 bouts in a direction)\n\n")
    cols = ['contrast', 'subset', 'nL', 'nR', 'meanL', 'meanR', 'diff', 't', 'p',
            'acc', 'acc_lo', 'acc_hi', 'signs', 'n_pos']
    fmt = lambda v: f'{v:.3g}' if isinstance(v, float) else str(v)
    w = [max(len(c), *(len(fmt(r[c])) for r in rows)) for c in cols]
    table = '  '.join(c.ljust(x) for c, x in zip(cols, w)) + '\n' + '\n'.join(
        '  '.join(fmt(r[c]).ljust(x) for c, x in zip(cols, w)) for r in rows)
    (out / 'summary_c.txt').write_text(hdr + table + '\n')
    with open(out / 'summary_c.csv', 'w') as fh:
        fh.write(','.join(cols) + '\n')
        for r in rows:
            fh.write(','.join(f'"{fmt(r[c])}"' for c in cols) + '\n')
    print(hdr + table)
    print(f'\nwrote {out}/fig_a_pmc_sets.png, fig_b_pairs.png, summary_c.txt, summary_c.csv')


if __name__ == '__main__':
    main()
