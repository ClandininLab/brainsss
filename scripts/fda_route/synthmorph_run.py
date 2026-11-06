"""SynthMorph route, part 2: run bifrost (affine-resampled moving, no ANTs stages) one run at a time, timed.

    python synthmorph_run.py --config config_synthmorph.json --runs s01

Stops a run (exit code 3) above --max-minutes, or when swap use grows more than --max-swap-gb. Adds the exact command,
timing, peak memory and swap to <run>/run_info.json. Writes nothing into the bifrost source tree.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synthmorph_prepare import RUNS, config  # noqa: E402

BIFROST_PY = os.path.expanduser("~/.venvs/bifrost/bin/python")
HERE = os.path.dirname(os.path.abspath(__file__))


def swap_mb():
    s = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(re.search(r"used = ([\d.]+)M", s).group(1))


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_one(absp, name, max_s, max_swap_mb):
    d = os.path.join(absp("synthmorph_outdir"), name)
    res = os.path.join(d, "bifrost")
    weights = absp("synthmorph_weights")
    cmd = ["/usr/bin/time", "-l", BIFROST_PY, os.path.join(HERE, "synthmorph_register.py"), weights,
           os.path.join(d, "moving_affine_in_fda.nii.gz"), os.path.join(d, "fixed_prepared.nii.gz"), res,
           "--skip_affine", "--skip_syn", "--moving_clip_limit", "-1", "--fixed_clip_limit", "-1", "-v"]
    if RUNS.get(name, {}).get("mirror_warp"):
        cmd.append("--mirror_warp")
    log = os.path.join(d, "bifrost_stdout.log")
    sw0 = swap_mb()
    peak = sw0
    t0 = time.time()
    stop = None
    with open(log, "w") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        while p.poll() is None:
            time.sleep(5)
            peak = max(peak, swap_mb())
            if time.time() - t0 > max_s:
                stop = "time limit"
            elif peak - sw0 > max_swap_mb:
                stop = "swap limit"
            if stop:
                p.terminate()
                p.wait()
                break
    secs = round(time.time() - t0)
    txt = open(log).read()
    rss = re.search(r"(\d+)\s+maximum resident set size", txt)
    mirror = re.search(r"Axis (\d) selected as mirror axis", txt)
    with open(os.path.join(d, "run_info.json")) as f:
        info = json.load(f)
    info.update({"command_register": " ".join(cmd), "weights_md5": md5(weights), "register_seconds": secs,
                 "register_exit_code": p.returncode, "register_stopped": stop,
                 "peak_rss_gb": round(int(rss.group(1)) / 2 ** 30, 2) if rss else None,
                 "swap_mb_start": sw0, "swap_mb_peak": peak,
                 "mirror_axis_selected": int(mirror.group(1)) if mirror else None})
    with open(os.path.join(d, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(name, json.dumps({k: info[k] for k in ("register_seconds", "register_exit_code", "register_stopped",
                                                  "peak_rss_gb", "swap_mb_start", "swap_mb_peak",
                                                  "mirror_axis_selected")}), flush=True)
    return stop is None and p.returncode == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", required=True, help="comma list, e.g. s01 or s02,s03,s04,s05")
    ap.add_argument("--max-minutes", type=float, default=30.0)
    ap.add_argument("--max-swap-gb", type=float, default=4.0)
    a = ap.parse_args()
    _, absp = config(a.config)
    for r in a.runs.split(","):
        if not run_one(absp, r, a.max_minutes * 60, a.max_swap_gb * 1024):
            sys.exit(3)


if __name__ == "__main__":
    main()
