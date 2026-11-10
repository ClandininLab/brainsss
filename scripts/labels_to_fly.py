"""Meanbrain combined labels -> one fly's anatomy grid and functional grid, nearest neighbour, through the inverse of link A and func2anat.

Standalone (python 3.6, antspyx; no brainsss import, no fda_route code). Not part of the pipeline.

    python3 labels_to_fly.py fly --labels-dir DIR --fly fly_001 [--flip-z] [--run-linka-if-missing] [--run-f2a-if-missing]
    python3 labels_to_fly.py summary --labels-dir DIR --flies fly_001,fly_002,... [--summary-out DIR]

dataset_path comes from users/<user>.json (--settings, default ../users/<login>.json next to this script).
Per fly, reads (never writes) <fly>/anat_0/moco/anatomy_channel_1_moc_mean{,_clean}.nii, the anat Bruker xml, <fly>/func_0/moco/functional_channel_1_moc_mean.nii,
<fly>/func_0/imaging/functional.xml, link A transforms under <fly>/<--linka-subdir> and func2anat transforms under <fly>/warp/func-to-anat_invtransforms_2umiso/.
Writes <fly>/<--out-subdir>/ (default warp/david_test/meanbrain_labels_v1/; refuses to overwrite unless --replace):
  labels_in_anat.nii.gz       uint16 on the anatomy grid (anatomy_channel_1_moc_mean.nii's array, identity affine as brainsss writes).
  labels_in_func.nii.gz       uint16 on the functional grid (functional_channel_1_moc_mean.nii's array = the native dF/F grid).
  brain_mask_anat.nii.gz, brain_mask_func.nii.gz, voxel_counts.csv, qc_labels_on_func_mean.png, labels_to_fly_report.json
  linkA_transforms/, func2anat_transforms/ only if a registration was run here (--run-linka / --run-f2a, or the *-if-missing variants);
  linkA_transforms/ then also holds template_2um.nii, fly_to_template_syn.nii and overlay_syn.png made as check_david_a2a.py makes them, and
  qc_linkA_old_vs_new.png puts the old overlay_syn.png (<fly>/<--linka-subdir>/) above the new one, with correlations of old and new fly_to_template_syn.nii.

Frames (all header-stripped as in link A and align_anat: array as stored, origin 0, identity direction, spacing in um):
  template / labels  meanbrain_combined_labels.nii.gz, 1 um grid; voxel (i, j, k) = meanbrain point (i, j, k) um (= David's template at 0.65282 x 0.65282 x 1).
  anat, link A       anatomy array (flipped in z first if link A used --flip-z), spacing from the anat Bruker xml (as check_david_a2a.py).
  anat, func2anat    anatomy array, spacing RES_ANAT_F2A; func: functional array, spacing RES_FUNC_F2A (the values preprocess.py's func2anat hard-codes).
Link A (check_david_a2a.py): fixed = template, moving = fly clean anat, Affine then SyN. ANTs fwdtransforms [1Warp, 0GenericAffine] bring the fly into the
template; labels go the other way: transformlist [0GenericAffine, 1InverseWarp], whichtoinvert [True, False].
func2anat (preprocess.py, align_anat.py): fixed = anat mean, moving = func ch1 mean, Affine; labels anat -> func: [0GenericAffine], whichtoinvert [True].
Hop 1: labels -> anat grid (link A frame), nearest neighbour; flip back in z if link A flipped; times the anat brain mask.
Hop 2: masked anat-grid labels -> func grid (func2anat frames), nearest neighbour.
Brain mask (anat): clean_anat.py's rule on anatomy_channel_1_moc_mean.nii (Gaussian sigma 10 voxels, triangle threshold / 2, largest connected piece).
Brain mask (func): the anat mask through hop 2. Labels outside the mask are set to 0 and counted.
Sanity numbers in the report: template warped onto the anat grid vs the fly's clean anat (correlation inside the mask); anat mean warped onto the func grid vs the
func ch1 mean (correlation inside the func mask). Summary: regions x flies, func-grid volumes; flags: empty in a fly, or a fly's volume outside
[RATIO_LO, RATIO_HI] x the median over flies.
"""
import argparse
import csv
import getpass
import glob
import hashlib
import json
import os
import shutil
import sys
import time
from xml.etree import ElementTree as ET

import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
from skimage.filters import threshold_triangle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import ants  # noqa: E402

RES_ANAT_F2A = (0.653, 0.653, 1.0)     # preprocess.py func2anat
RES_FUNC_F2A = (2.611, 2.611, 5.0)
ISO = (2.0, 2.0, 2.0)
LABELS = 'meanbrain_combined_labels.nii.gz'
LUT = 'meanbrain_combined_labels_lut.csv'
CTBL = 'meanbrain_combined_labels.ctbl'
QC_FRACTIONS = (0.25, 0.5, 0.75)
OVERLAY_Z_FRACTIONS = (0.25, 0.5, 0.75)      # check_david_a2a.Z_FRACTIONS
RATIO_LO, RATIO_HI = 0.5, 2.0


def log(msg):
    print('[{}] {}'.format(time.strftime('%H:%M:%S'), msg), flush=True)


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def get_resolution(xml_file):
    """micronsPerPixel X, Y, Z from a Bruker xml (same parse as brainsss.get_resolution)."""
    root = ET.parse(xml_file).getroot()
    res = {}
    for sv in root.findall('PVStateShard')[0].findall('PVStateValue'):
        if sv.get('key') == 'micronsPerPixel':
            for iv in sv.findall('IndexedValue'):
                res[iv.get('index')] = float(iv.get('value'))
    return res['XAxis'], res['YAxis'], res['ZAxis']


def find_xml(folder, name):
    """Bruker xml: <folder>/<name>, else <folder>/../imaging/<name>, else the only non-Voltage xml there (as check_david_a2a.py)."""
    for d in (folder, os.path.join(os.path.dirname(folder), 'imaging')):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
        cand = [f for f in sorted(glob.glob(os.path.join(d, '*.xml'))) if 'Voltage' not in f]
        if len(cand) == 1:
            return cand[0]
    sys.exit('no Bruker xml {} near {}'.format(name, folder))


def load(path):
    return np.asarray(nib.load(path).dataobj).squeeze().astype('float32')


def to_ants(arr, spacing):
    img = ants.from_numpy(np.ascontiguousarray(arr.astype('float32')))
    img.set_spacing(tuple(float(s) for s in spacing))
    return img


def save_label(arr, path):
    nib.Nifti1Image(arr.astype('uint16'), np.eye(4)).to_filename(path)


def brain_mask(anat):
    """clean_anat.py's rule: Gaussian sigma 10 voxels, triangle threshold / 2, largest connected piece."""
    b = ndi.gaussian_filter(anat, sigma=10)
    thr = threshold_triangle(b)
    b[b < thr / 2] = 0
    lab, n = ndi.label(b)
    return lab == (np.bincount(lab.ravel())[1:].argmax() + 1)


def find_transforms(folder, need_warp):
    """One *GenericAffine.mat (and one *1InverseWarp.nii.gz if need_warp) anywhere under folder; None if the folder has none."""
    if not os.path.isdir(folder):
        return None
    aff = sorted(glob.glob(os.path.join(folder, '**', '*GenericAffine.mat'), recursive=True))
    inv = sorted(glob.glob(os.path.join(folder, '**', '*1InverseWarp.nii.gz'), recursive=True))
    if not aff and not inv:
        return None
    if len(aff) != 1 or (need_warp and len(inv) != 1):
        sys.exit('expected one affine{} under {}, found affines {} and inverse warps {}'.format(' and one inverse warp' if need_warp else '', folder, aff, inv))
    return {'affine': aff[0], 'inverse_warp': inv[0] if need_warp else None}


def keep_transforms(tlist, out_dir, prefix):
    os.makedirs(out_dir, exist_ok=True)
    kept = {}
    for p in tlist:
        if p.endswith('GenericAffine.mat'):
            k, name = 'affine', prefix + '_0GenericAffine.mat'
        elif p.endswith('1InverseWarp.nii.gz'):
            k, name = 'inverse_warp', prefix + '_1InverseWarp.nii.gz'
        elif p.endswith('1Warp.nii.gz'):
            k, name = 'warp', prefix + '_1Warp.nii.gz'
        else:
            continue
        shutil.copyfile(p, os.path.join(out_dir, name))
        kept[k] = os.path.join(out_dir, name)
    return kept


def normalize(brain):
    """check_david_a2a.normalize: 1-99 percentile to 0-1."""
    brain = np.nan_to_num(brain.astype('float32'))
    lo, hi = np.percentile(brain, [1, 99])
    if hi <= lo:
        return np.zeros_like(brain)
    return np.clip((brain - lo) / (hi - lo), 0, 1)


def save_overlay(template, fly, stage, png_file):
    """check_david_a2a.save_overlay: red = fly, green = template, at Z_FRACTIONS of the template depth."""
    template, fly = normalize(template), normalize(fly)
    z_planes = [int(round(f * (template.shape[2] - 1))) for f in OVERLAY_Z_FRACTIONS]
    fig, axes = plt.subplots(1, len(z_planes), figsize=(6 * len(z_planes), 4))
    for ax, z in zip(axes, z_planes):
        rgb = np.zeros(template.shape[:2] + (3,), dtype='float32')
        rgb[..., 0] = fly[:, :, z]
        rgb[..., 1] = template[:, :, z]
        ax.imshow(np.transpose(rgb, (1, 0, 2)))
        ax.set_title('{} | z = {} ({} um)'.format(stage, z, z * ISO[2]))
        ax.axis('off')
    fig.suptitle('red = fly, green = template')
    fig.tight_layout()
    fig.savefig(png_file, dpi=150, bbox_inches='tight')
    plt.close(fig)


def linka_old_vs_new(fly, old_dir, new_dir, out_png, note=None):
    """Old check_david_a2a overlay_syn.png above the new one; correlations of the old and new fly_to_template_syn.nii with each other and with the
    template, over voxels where both warped flies are > 0."""
    old_png, new_png = os.path.join(old_dir, 'overlay_syn.png'), os.path.join(new_dir, 'overlay_syn.png')
    stats = {'old_overlay': old_png if os.path.exists(old_png) else None}
    old_nii, new_nii = os.path.join(old_dir, 'fly_to_template_syn.nii'), os.path.join(new_dir, 'fly_to_template_syn.nii')
    tmpl = os.path.join(new_dir, 'template_2um.nii')
    if os.path.exists(old_nii):
        o, n, t = load(old_nii), load(new_nii), load(tmpl)
        if o.shape == n.shape == t.shape:
            m = (o > 0) & (n > 0)
            stats.update({'voxels': int(m.sum()), 'corr_old_new': corr_in(o, n, m), 'corr_old_template': corr_in(o, t, m), 'corr_new_template': corr_in(n, t, m)})
        else:
            stats['shape_mismatch'] = [list(o.shape), list(n.shape), list(t.shape)]
    imgs = [(stats['old_overlay'], 'old link A (check_david_a2a run)'), (new_png, 'new link A (this run)')]
    imgs = [(pth, ttl) for pth, ttl in imgs if pth]
    fig, axes = plt.subplots(len(imgs), 1, figsize=(18, 4.6 * len(imgs)))
    axes = np.atleast_1d(axes)
    for ax, (pth, ttl) in zip(axes, imgs):
        ax.imshow(plt.imread(pth))
        ax.set_title(ttl, fontsize=13)
        ax.axis('off')
    txt = ', '.join('{} {}'.format(k, round(v, 4) if isinstance(v, float) else v) for k, v in stats.items() if k.startswith('corr') or k == 'voxels')
    title = '{}: SyN overlays, red = fly, green = template. {}'.format(fly, txt or 'no old fly_to_template_syn.nii to compare')
    if note:
        title += '\nNote: ' + note
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110, bbox_inches='tight')
    plt.close(fig)
    return stats


def run_linka(template_path, anat_clean, anat_res, flip_z, out_dir):
    """Link A exactly as check_david_a2a.py (template header spacing, fly xml spacing, 2 um iso, Affine then SyN), keeping the transforms."""
    tn = nib.load(template_path)
    fixed = ants.resample_image(to_ants(load(template_path), tn.header.get_zooms()[:3]), ISO, use_voxels=False)
    mv = anat_clean[:, :, ::-1] if flip_z else anat_clean
    moving = ants.resample_image(to_ants(mv, anat_res), ISO, use_voxels=False)
    aff = ants.registration(fixed, moving, type_of_transform='Affine')
    syn = ants.registration(fixed, moving, type_of_transform='SyN', initial_transform=aff['fwdtransforms'][0])
    kept = keep_transforms(syn['fwdtransforms'] + syn['invtransforms'], out_dir, 'linkA')
    ants.image_write(fixed, os.path.join(out_dir, 'template_2um.nii'))
    ants.image_write(syn['warpedmovout'], os.path.join(out_dir, 'fly_to_template_syn.nii'))
    save_overlay(fixed.numpy(), syn['warpedmovout'].numpy(), 'syn', os.path.join(out_dir, 'overlay_syn.png'))
    return kept


def run_f2a(anat_mean, func_mean, out_dir):
    """func2anat exactly as preprocess.py / align_anat.py (anat at RES_ANAT_F2A -> 2 um iso fixed, func at RES_FUNC_F2A moving, Affine)."""
    fixed = ants.resample_image(to_ants(anat_mean, RES_ANAT_F2A), ISO, use_voxels=False)
    moving = to_ants(func_mean, RES_FUNC_F2A)
    reg = ants.registration(fixed, moving, type_of_transform='Affine')
    return keep_transforms(reg['fwdtransforms'], out_dir, 'func2anat')


def corr_in(a, b, m):
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 10 else None


def read_lut(labels_dir):
    return {int(r['id']): r for r in csv.DictReader(open(os.path.join(labels_dir, LUT)))}


def read_ctbl(labels_dir):
    col = {}
    for line in open(os.path.join(labels_dir, CTBL)):
        if line.startswith('#') or not line.strip():
            continue
        p = line.split()
        col[int(p[0])] = tuple(int(v) / 255.0 for v in p[2:5])
    return col


def edges2d(sl):
    e = np.zeros(sl.shape, bool)
    d0, d1 = np.diff(sl, axis=0) != 0, np.diff(sl, axis=1) != 0
    e[:-1] |= d0
    e[1:] |= d0
    e[:, :-1] |= d1
    e[:, 1:] |= d1
    return e & ((sl > 0) | ndi.binary_dilation(sl > 0))


def qc_figure(func_mean, lab, res, lut, col, fly, path):
    nz = func_mean.shape[2]
    zs = [int(round(f * (nz - 1))) for f in QC_FRACTIONS]
    nx, ny = func_mean.shape[:2]
    w, h = nx * res[0], ny * res[1]
    fig, axes = plt.subplots(1, len(zs), figsize=(6.0 * len(zs), 6.0 * h / w + 0.9), facecolor='black')
    drawn = {k for k, r in lut.items() if r.get('source', '').startswith('drawn')}
    for ax, z in zip(axes, zs):
        img = func_mean[:, :, z]
        lo, hi = np.percentile(img, (1, 99.8))
        ext = (-res[0] / 2, (nx - 0.5) * res[0], (ny - 0.5) * res[1], -res[1] / 2)
        ax.imshow(img.T, cmap='gray', vmin=lo, vmax=hi, extent=ext, interpolation='nearest')
        sl = lab[:, :, z].astype(int)
        cen = np.where(np.isin(sl, list(drawn)), 0, sl)
        rgba = np.zeros(sl.shape + (4,), 'float32')
        rgba[edges2d(cen)] = (1, 1, 1, 0.8)
        ax.imshow(np.transpose(rgba, (1, 0, 2)), extent=ext, interpolation='nearest')
        for k in drawn:
            m = sl == k
            if m.any():
                ax.contour(np.arange(nx) * res[0], np.arange(ny) * res[1], m.T.astype(float), levels=[0.5], colors=[col.get(k, (1, 1, 0))], linewidths=1.6)
        ax.set_xlim(ext[1], ext[0])       # array x -> fly's right (template convention): fly's left on screen right
        ax.set_ylim(ext[2], ext[3])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title('{}  func z = {} / {}'.format(fly, z, nz), color='white', fontsize=11)
    fig.suptitle('Labels on the mean functional image (channel 1). Thin white: JRC central labels; coloured: drawn MED, LO, LP. '
                 'Fly\'s left on screen right (if the fly array follows the template).', color='white', fontsize=10)
    fig.savefig(path, dpi=130, facecolor='black', bbox_inches='tight')
    plt.close(fig)


def do_fly(a, dataset):
    fly = a.fly if a.fly.startswith('fly_') else 'fly_' + a.fly
    fd = os.path.join(dataset, fly)
    out = os.path.join(fd, a.out_subdir)
    if os.path.exists(out) and not a.replace:
        sys.exit('{} exists; use --replace'.format(out))
    p = {'anat_mean': os.path.join(fd, 'anat_0', 'moco', 'anatomy_channel_1_moc_mean.nii'),
         'anat_clean': os.path.join(fd, 'anat_0', 'moco', 'anatomy_channel_1_moc_mean_clean.nii'),
         'func_mean': os.path.join(fd, 'func_0', 'moco', 'functional_channel_1_moc_mean.nii'),
         'labels': os.path.join(a.labels_dir, LABELS), 'lut': os.path.join(a.labels_dir, LUT)}
    missing = ['{}: {}'.format(k, v) for k, v in p.items() if not os.path.exists(v)]
    if missing:
        sys.exit('missing input(s), nothing written:\n  ' + '\n  '.join(missing))     # exit status 1
    os.makedirs(out, exist_ok=True)
    p['anat_xml'] = find_xml(os.path.dirname(p['anat_mean']), 'anatomy.xml')
    p['func_xml'] = find_xml(os.path.join(fd, 'func_0', 'imaging'), 'functional.xml')
    anat_res = tuple(float(v) for v in a.anat_res.split(',')) if a.anat_res else get_resolution(p['anat_xml'])
    func_res_xml = get_resolution(p['func_xml'])
    log('{}: anat res (link A frame) {}, func res xml {}'.format(fly, anat_res, func_res_xml))
    anat_mean, anat_clean, func_mean = load(p['anat_mean']), load(p['anat_clean']), load(p['func_mean'])

    # ---- transforms
    la = None if a.run_linka else find_transforms(os.path.join(fd, a.linka_subdir), need_warp=True)
    linka_src = 'found'
    linka_qc = None
    if la is None:
        if not (a.run_linka or a.run_linka_if_missing):
            sys.exit('no link A transforms under {} (use --run-linka-if-missing with --template)'.format(os.path.join(fd, a.linka_subdir)))
        if not a.template:
            sys.exit('--run-linka / --run-linka-if-missing need --template')
        log('running link A (Affine then SyN), as check_david_a2a.py')
        la = run_linka(a.template, anat_clean, anat_res, a.flip_z, os.path.join(out, 'linkA_transforms'))
        linka_src = 'run here'
        linka_qc = linka_old_vs_new(fly, os.path.join(fd, a.linka_subdir), os.path.join(out, 'linkA_transforms'), os.path.join(out, 'qc_linkA_old_vs_new.png'), a.note)
        log('link A old vs new: {}'.format(linka_qc))
    f2 = None if a.run_f2a else (find_transforms(os.path.join(fd, 'warp', 'func-to-anat_invtransforms_2umiso'), need_warp=False) or
                                 find_transforms(os.path.join(fd, 'warp', 'func-to-anat_fwdtransforms_2umiso'), need_warp=False))
    f2a_src = 'found'
    if f2 is None:
        if not (a.run_f2a or a.run_f2a_if_missing):
            sys.exit('no func2anat transform under {}/warp/func-to-anat_*transforms_2umiso (use --run-f2a-if-missing)'.format(fd))
        log('running func2anat (Affine), as preprocess.py')
        f2 = run_f2a(anat_mean, func_mean, os.path.join(out, 'func2anat_transforms'))
        f2a_src = 'run here'
    log('link A: {} ({}); func2anat: {} ({})'.format(la, linka_src, f2['affine'], f2a_src))

    # ---- hop 1: labels -> anat grid (link A frame)
    labels = load(p['labels'])
    lab_img = to_ants(labels, (1.0, 1.0, 1.0))
    anat_ref = to_ants(anat_clean[:, :, ::-1] if a.flip_z else anat_clean, anat_res)
    tl, inv = [la['affine'], la['inverse_warp']], [True, False]
    la_anat = ants.apply_transforms(fixed=anat_ref, moving=lab_img, transformlist=tl, whichtoinvert=inv, interpolator=a.interp).numpy()
    tmpl_anat = None
    if a.template:
        tn = nib.load(a.template)
        tmpl_anat = ants.apply_transforms(fixed=anat_ref, moving=to_ants(load(a.template), tn.header.get_zooms()[:3]), transformlist=tl, whichtoinvert=inv).numpy()
    if a.flip_z:
        la_anat = la_anat[:, :, ::-1]
        tmpl_anat = tmpl_anat[:, :, ::-1] if tmpl_anat is not None else None
    la_anat = np.rint(la_anat).astype('int32')
    mask_a = brain_mask(anat_mean.copy())
    before = la_anat.copy()
    la_anat[~mask_a] = 0

    # ---- hop 2: anat grid -> func grid (func2anat frames)
    func_ref = to_ants(func_mean, RES_FUNC_F2A)
    t2, i2 = [f2['affine']], [True]
    la_func = np.rint(ants.apply_transforms(fixed=func_ref, moving=to_ants(la_anat, RES_ANAT_F2A), transformlist=t2, whichtoinvert=i2,
                                            interpolator=a.interp).numpy()).astype('int32')
    mask_f = ants.apply_transforms(fixed=func_ref, moving=to_ants(mask_a.astype('float32'), RES_ANAT_F2A), transformlist=t2, whichtoinvert=i2,
                                   interpolator='nearestNeighbor').numpy() > 0.5
    anat_in_func = ants.apply_transforms(fixed=func_ref, moving=to_ants(anat_mean, RES_ANAT_F2A), transformlist=t2, whichtoinvert=i2).numpy()

    save_label(la_anat, os.path.join(out, 'labels_in_anat.nii.gz'))
    save_label(la_func, os.path.join(out, 'labels_in_func.nii.gz'))
    save_label(mask_a, os.path.join(out, 'brain_mask_anat.nii.gz'))
    save_label(mask_f, os.path.join(out, 'brain_mask_func.nii.gz'))

    # ---- counts, QC
    lut = read_lut(a.labels_dir)
    va, vf = float(np.prod(anat_res)), float(np.prod(func_res_xml))
    ca, cb, cf = (dict(zip(*np.unique(x[x > 0], return_counts=True))) for x in (la_anat, before, la_func))
    rows = []
    for k in sorted(lut):
        r = lut[k]
        rows.append({'id': k, 'name': r['name'], 'side': r['side'], 'certainty': r.get('certainty', ''),
                     'anat_voxels_before_mask': int(cb.get(k, 0)), 'anat_voxels': int(ca.get(k, 0)), 'anat_um3': round(ca.get(k, 0) * va, 1),
                     'func_voxels': int(cf.get(k, 0)), 'func_um3': round(cf.get(k, 0) * vf, 1)})
    with open(os.path.join(out, 'voxel_counts.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    qc_figure(func_mean, la_func, func_res_xml, lut, read_ctbl(a.labels_dir), fly, os.path.join(out, 'qc_labels_on_func_mean.png'))
    files = {k: v for k, v in p.items()}
    files.update({'linkA_affine': la['affine'], 'linkA_inverse_warp': la['inverse_warp'], 'func2anat_affine': f2['affine']})
    rep = {'fly': fly, 'files': files, 'md5': {k: md5(v) for k, v in files.items() if v and os.path.isfile(v)}, 'linkA_source': linka_src,
           'func2anat_source': f2a_src, 'linkA_old_vs_new': linka_qc, 'note': a.note, 'flip_z': a.flip_z, 'interpolator': a.interp,
           'anat_res_linkA_um': anat_res, 'anat_res_func2anat_um': RES_ANAT_F2A, 'func_res_func2anat_um': RES_FUNC_F2A, 'func_res_xml_um': func_res_xml,
           'res_mismatch_xml_vs_func2anat': {'anat': [round(x - y, 4) for x, y in zip(anat_res, RES_ANAT_F2A)],
                                             'func': [round(x - y, 4) for x, y in zip(func_res_xml, RES_FUNC_F2A)]},
           'shapes': {'anat': list(anat_mean.shape), 'func': list(func_mean.shape), 'labels': list(labels.shape)},
           'mask_voxels': {'anat': int(mask_a.sum()), 'func': int(mask_f.sum())},
           'labelled_voxels': {'anat_before_mask': int((before > 0).sum()), 'anat': int((la_anat > 0).sum()), 'func': int((la_func > 0).sum())},
           'labels_present': {'anat': len(ca), 'func': len(cf), 'lut': len(lut)},
           'sanity_corr': {'template_on_anat_vs_clean_anat_in_mask': corr_in(tmpl_anat, anat_clean, mask_a) if tmpl_anat is not None else None,
                           'anat_on_func_vs_func_mean_in_mask': corr_in(anat_in_func, func_mean, mask_f)}}
    dff = sorted(glob.glob(os.path.join(fd, 'func_0', 'playground', '*native*dff*.h5')))
    if dff:
        try:
            import h5py
            with h5py.File(dff[0], 'r') as h:
                rep['dff_grid'] = {'file': dff[0], 'shape': list(h[list(h.keys())[0]].shape)}
            rep['dff_grid']['xyz_matches_func_mean'] = rep['dff_grid']['shape'][:3] == list(func_mean.shape)
        except Exception as e:  # noqa: BLE001
            rep['dff_grid'] = {'file': dff[0], 'error': str(e)}
    json.dump(rep, open(os.path.join(out, 'labels_to_fly_report.json'), 'w'), indent=1)
    log(json.dumps({k: rep[k] for k in ('labelled_voxels', 'labels_present', 'sanity_corr', 'res_mismatch_xml_vs_func2anat')}))


def do_summary(a, dataset):
    flies = [f if f.startswith('fly_') else 'fly_' + f for f in a.flies.split(',')]
    lut = read_lut(a.labels_dir)
    vol = {}
    for fly in flies:
        p = os.path.join(dataset, fly, a.out_subdir, 'voxel_counts.csv')
        if not os.path.exists(p):
            log('missing {}'.format(p))
            continue
        vol[fly] = {int(r['id']): float(r['func_um3']) for r in csv.DictReader(open(p))}
    os.makedirs(a.summary_out, exist_ok=True)
    rows, flags = [], []
    for k in sorted(lut):
        v = {f: vol[f].get(k, 0.0) for f in vol}
        med = float(np.median(list(v.values()))) if v else 0.0
        row = {'id': k, 'name': lut[k]['name'], 'side': lut[k]['side'], 'certainty': lut[k].get('certainty', ''), 'median_um3': round(med, 1)}
        for f in vol:
            row[f] = round(v[f], 1)
            if v[f] == 0:
                flags.append({'name': lut[k]['name'], 'fly': f, 'flag': 'empty', 'um3': 0.0, 'ratio_to_median': 0.0})
            elif med > 0 and not RATIO_LO <= v[f] / med <= RATIO_HI:
                flags.append({'name': lut[k]['name'], 'fly': f, 'flag': 'outside {}-{} x median'.format(RATIO_LO, RATIO_HI), 'um3': round(v[f], 1),
                              'ratio_to_median': round(v[f] / med, 2)})
        rows.append(row)
    for fn, rr in (('func_volumes_per_fly.csv', rows), ('flags.csv', flags)):
        with open(os.path.join(a.summary_out, fn), 'w', newline='') as f:
            if rr:
                w = csv.DictWriter(f, fieldnames=list(rr[0]))
                w.writeheader()
                w.writerows(rr)
    log('summary: {} flies, {} flags -> {}'.format(len(vol), len(flags), a.summary_out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['fly', 'summary'])
    ap.add_argument('--labels-dir', required=True, help='folder with meanbrain_combined_labels.nii.gz, _lut.csv, .ctbl')
    ap.add_argument('--settings', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'users', getpass.getuser() + '.json'))
    ap.add_argument('--fly')
    ap.add_argument('--flies')
    ap.add_argument('--linka-subdir', default=os.path.join('warp', 'david_test'), help='where link A transforms are, relative to the fly folder')
    ap.add_argument('--out-subdir', default=os.path.join('warp', 'david_test', 'meanbrain_labels_v1'))
    ap.add_argument('--flip-z', action='store_true', help='link A was run with --flip-z for this fly')
    ap.add_argument('--anat-res', help='x,y,z um; overrides the anat xml (only if link A used other values)')
    ap.add_argument('--template', help="David's template_syn2_channel_1_centred.nii (for --run-linka-if-missing and the sanity correlation)")
    ap.add_argument('--run-linka', action='store_true', help='always run link A here (as check_david_a2a.py) and keep its transforms')
    ap.add_argument('--run-linka-if-missing', action='store_true')
    ap.add_argument('--run-f2a', action='store_true', help='always run func2anat here (as preprocess.py) into the output folder; existing warp/ files untouched')
    ap.add_argument('--run-f2a-if-missing', action='store_true')
    ap.add_argument('--interp', default='nearestNeighbor', choices=['nearestNeighbor', 'genericLabel'])
    ap.add_argument('--replace', action='store_true')
    ap.add_argument('--note', help='free text written into labels_to_fly_report.json and the title of qc_linkA_old_vs_new.png')
    ap.add_argument('--summary-out', help='default: <later_path from --settings>/meanbrain_labels_v1_summary')
    ap.add_argument('--dataset-path', help='overrides dataset_path from --settings (local tests only)')
    a = ap.parse_args()
    settings = json.load(open(a.settings)) if os.path.exists(a.settings) else {}
    if not (a.dataset_path or 'dataset_path' in settings):
        sys.exit('no dataset_path: settings file {} missing or without dataset_path'.format(a.settings))
    dataset = a.dataset_path or settings['dataset_path']
    if a.mode == 'summary' and not a.summary_out:
        a.summary_out = os.path.join(settings['later_path'], 'meanbrain_labels_v1_summary')
    if a.mode == 'fly':
        if not a.fly:
            sys.exit('--fly is required')
        do_fly(a, dataset)
    else:
        if not a.flies:
            sys.exit('--flies is required')
        do_summary(a, dataset)


if __name__ == '__main__':
    main()
