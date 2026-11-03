"""Record the chosen step-4 run as the bridge, with a status level (e.g. PROVISIONAL) shown at the top of
the README.

    python finalise_bridge.py --config config_local.json --run withOL_fx1 --status PROVISIONAL \
        --line "central brain credible" --line "optic lobes plausible but unvalidated" ...

Writes bridge_CHOSEN.json (run, init, transform files and how to use them, status, reasons, QC gate). Refuses
runs that fail the optic-lobe QC gate (common.qc_gate). A previous bridge_CHOSEN.json for another run is kept as
bridge_CHOSEN_archived_<run>.json. The initial transform itself is finalised separately with
step2_init_affine.py --choose.
"""
import argparse
import datetime
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True, help="step-4 run id, e.g. withOL_fx1")
    ap.add_argument("--status", default="PROVISIONAL")
    ap.add_argument("--line", action="append", default=[], help="status line for the README (repeatable)")
    ap.add_argument("--reason", action="append", default=[], help="reason for the choice (repeatable)")
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    out = cfg["outdir"]
    o = lambda n: os.path.join(out, n)  # noqa: E731
    mask_ver, tag, fx, var = C.parse_run(a.run)
    files = {"forward_composite": f"Composite_{a.run}.h5", "inverse_composite": f"InverseComposite_{a.run}.h5",
             "affine_stage": f"affine_stage_{a.run}.txt", "init": f"init_affine_B_via_luke_{tag}.txt",
             "labels_in_meanbrain": f"jrc_labels_in_meanbrain_{a.run}.nii.gz"}
    missing = [f for f in files.values() if not os.path.exists(o(f))]
    if missing:
        raise SystemExit(f"missing outputs for {a.run}: {missing}")
    gate = C.qc_gate(out, a.run)
    if not gate["pass"]:
        raise SystemExit(f"{a.run} fails the optic-lobe QC gate (inside {gate['mask']} < {gate['threshold']}): "
                         f"{gate['inside']}")
    p4 = o(f"params_step4_{a.run}.json")
    reg = json.load(open(p4)) if os.path.exists(p4) else {}
    # archive the previous choice (its files stay in place: they are named by run)
    archived = None
    if os.path.exists(o("bridge_CHOSEN.json")):
        prev = json.load(open(o("bridge_CHOSEN.json")))
        if prev.get("run") != a.run:
            archived = f"bridge_CHOSEN_archived_{prev['run']}.json"
            prev["superseded"] = {"by": a.run, "date": datetime.date.today().isoformat()}
            with open(o(archived), "w") as f:
                json.dump(prev, f, indent=2)
    rec = {
        "run": a.run, "mask": mask_ver, "x": fx, "variant": var.lstrip("_"), "status": a.status,
        "status_lines": a.line, "reasons": a.reason, "date": datetime.date.today().isoformat(), "files": files,
        "qc_gate": gate,
        "reproducible": {"random_seed_step4": reg.get("random_seed"), "itk_threads": reg.get("itk_threads"),
                         "note": "seeded via common.register; bit-reproducible when itk_threads == '1'"},
        "usage": {
            "meanbrain_space_image_to_JRC2018F": f"ants.apply_transforms(fixed=jrc2018f_2um_stripped, moving=<img>, "
                                                 f"transformlist=['{files['forward_composite']}'])",
            "JRC2018F_labels_to_meanbrain": f"ants.apply_transforms(fixed=<meanbrain grid>, moving=<labels>, "
                                            f"transformlist=['{files['inverse_composite']}'], interpolator='genericLabel')",
            "note": "Both images header-stripped (common.load_stripped): raw array, real spacing, origin 0, identity direction.",
        },
    }
    with open(o("bridge_CHOSEN.json"), "w") as f:
        json.dump(rec, f, indent=2)
    status = {"level": f"{a.status} — bridge = run `{a.run}` (`{files['forward_composite']}` / "
                       f"`{files['inverse_composite']}`)",
              "lines": a.line + [f"Reason: {r}" for r in a.reason] +
                       [f"Optic-lobe QC gate passed (MED/LP inside the Li brain mask: "
                        + ", ".join(f"{k} {v}" for k, v in gate["inside"].items()) + f"; threshold {gate['threshold']})."]
                       + ([f"Previous bridge archived in `{archived}` (its files are kept under their run names)."]
                          if archived else [])}
    man = C.load_manifest(out)
    # step-5 note said "Not finalised (--choose) pending review": update it
    s5 = man["steps"].get("step5_qc", {})
    if s5.get("notes"):
        s5n = [n.replace("Not finalised (--choose) pending review.", f"Finalised as {a.run} ({a.status}, "
                         f"{rec['date']}; see bridge_CHOSEN.json).") for n in s5["notes"]]
        C.update_manifest(out, "step5_qc", notes=s5n)
    man7 = C.load_manifest(out)["steps"].get("step7_finalise_bridge", {})
    f7 = dict(man7.get("files", {}), **{"bridge_CHOSEN.json": "The chosen bridge: run, status, QC gate, transform "
                                                              "files, usage."})
    if archived:
        f7[archived] = f"Superseded bridge record (run {prev['run']}), replaced by {a.run}."
    C.update_manifest(out, "step7_finalise_bridge", params={k: rec[k] for k in ("run", "status", "date", "qc_gate")},
                      files=f7,
                      notes=[f"Status {a.status}: " + "; ".join(a.line)] + [f"Reason: {r}" for r in a.reason],
                      status=status)
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
