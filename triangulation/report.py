"""Assemble output/report.md from the JSON summaries written by calibrate.py / evaluate.py.

    python report.py [--tags "" _excl-pose01]

Each tag is one calibration run (e.g. the as-shot data and a diagnostic run with a pose excluded).
Hand-written analysis is taken from report_notes.md (project root) if it exists.
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from calibrate import STOP_INTRINSIC_RMS, STOP_ROW_ERR
from common import BOARD, NOMINAL_BASELINE_MM, OUT, ROOT, load_json

TARGET_MM = 10.0


def f(v, n=2):
    return f"{v:.{n}f}"


def pf(ok: bool) -> str:
    return "PASS" if ok else "**FAIL**"


def table(header, rows) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def section_run(tag: str) -> str:
    s = load_json(f"calib_summary{tag}.json")
    ev_path = os.path.join(OUT, f"eval_summary{tag}.json")
    ev = load_json(f"eval_summary{tag}.json") if os.path.exists(ev_path) else None
    chosen = s["chosen"]
    title = "As shot (all 6 poses)" if not tag else f"Diagnostic run: poses {', '.join(s['excluded'])} excluded"
    skip = s.get("stereo_excluded") or []
    L = [f"## {title}", "", f"Calibration poses: {', '.join(s['poses'])}"
         + (f" (stereo step without {', '.join(skip)}: moved between A and B; used for intrinsics only)" if skip else "")
         + f". Chosen distortion model: **{chosen}** "
         "(lowest leave-one-pose-out 3D distance RMS; the simpler model is kept when within 5 %).", ""]
    diag = s["diag_px"]

    # ---- intrinsics
    L += ["### Intrinsics (A and B views together)", ""]
    rows = []
    for m, r in s["models"].items():
        K, D, sd = np.array(r["intr"]["K"]), r["intr"]["D"], r["intr"]["std"]
        rows.append([m + (" (chosen)" if m == chosen else ""), f(r["intr"]["rms"], 3),
                     f"{K[0,0]:.1f} ± {sd['fx']:.1f}", f"{K[1,1]:.1f} ± {sd['fy']:.1f}",
                     f"{K[0,2]:.1f} ± {sd['cx']:.1f}", f"{K[1,2]:.1f} ± {sd['cy']:.1f}",
                     f"{D[0]:.4f} ± {sd['k1']:.4f}", f"{D[1]:.4f} ± {sd['k2']:.4f}",
                     f"{D[2]:.4f}, {D[3]:.4f}", f"{D[4]:.3f} ± {sd['k3']:.3f}" if m.endswith("k3") else "0 (fixed)",
                     f"{K[0,0]/diag:.3f}"])
    L += [table(["model", "RMS px", "fx", "fy", "cx", "cy", "k1", "k2", "p1, p2", "k3", "fx / diag"], rows), ""]
    r = s["models"][chosen]
    L += [f"Intrinsic RMS {f(r['intr']['rms'],3)} px vs limit {STOP_INTRINSIC_RMS:g} px: {pf(r['intr']['rms'] <= STOP_INTRINSIC_RMS)}. "
          f"Sanity: fx/diag = {np.array(r['intr']['K'])[0,0]/diag:.3f} (expected ≈ 0.55 for a 24 mm-equivalent lens).", ""]
    pv = r["intr"]["per_view"]
    L += ["Per-view reprojection RMS (px, chosen model):", "",
          table(["view"] + list(pv), [["RMS"] + [f(v) for v in pv.values()]]), ""]

    # ---- stereo
    st = r["stereo"]
    T = np.array(st["T"])
    L += ["### Stereo extrinsics (CALIB_FIX_INTRINSIC)", "",
          table(["quantity", "value"], [
              ["stereo RMS (px)", f(st["rms"], 3)],
              ["T (mm)", f"[{T[0]:.2f}, {T[1]:.2f}, {T[2]:.2f}]"],
              ["\\|T\\| (mm)", f"{st['baseline']:.2f}  (nominal {NOMINAL_BASELINE_MM:.0f}; {pf(abs(st['baseline']-NOMINAL_BASELINE_MM) <= 3)} vs ±3 mm)"],
              ["R angle (deg)", f(st["rot_deg"], 3)],
              ["R axis", "[" + ", ".join(f"{a:.3f}" for a in st["rot_axis"]) + "]"],
              ["per-pose stereo RMS A / B (px)", "; ".join(f"{p}: {v[0]:.2f}/{v[1]:.2f}" for p, v in st["per_view"].items())],
          ]), ""]
    rp = r["repeat"]
    rows = [[p, "[" + ", ".join(f"{t:.2f}" for t in q["T"]) + "]", f(q["norm"]), f(q["rot_deg"], 3), f(q["dev_mm"]),
             f(q["dev_deg"], 3), f(q["board_depth"], 0)] for p, q in rp["per_pose"].items()]
    L += ["Holder repeatability (T_AB from solvePnP of the board in A and in B, per pose; indicative only):", "",
          table(["pose", "T_AB (mm)", "\\|T_AB\\|", "angle (deg)", "dev. from stereo T (mm)", "dev. from stereo R (deg)", "board Z (mm)"], rows), "",
          f"Mean deviation {f(rp['dev_mm_mean'])} mm (max {f(rp['dev_mm_max'])} mm), {f(rp['dev_deg_mean'],3)}° (max {f(rp['dev_deg_max'],3)}°); "
          f"std of T_AB components [{', '.join(f(v) for v in rp['T_std'])}] mm. "
          "Per-pose PnP on a non-flat board is itself biased, so this overstates the holder's own scatter.", ""]

    # ---- rectification
    rr, vr = r["rows"], r["val_rows"]
    L += ["### Rectification (alpha = 0)", "",
          table(["pose", "mean |yA−yB| (px)", "max (px)", "signed mean (px)"],
                [[p, f(q["mean"]), f(q["max"]), f(q["signed_mean"])] for p, q in {**rr["per_pose"], **vr["per_pose"]}.items()]), "",
          f"Calibration poses: mean {f(rr['mean'])} px, max {f(rr['max'])} px; validation: mean {f(vr['mean'])} px, max {f(vr['max'])} px "
          f"(target < 0.5 px; stop limit {STOP_ROW_ERR:g} px: {pf(max(rr['mean'], vr['mean']) <= STOP_ROW_ERR)}).", ""]

    if ev:
        L += ["### Accuracy on the board (known geometry)", ""]
        rows = []
        for m in ev["validation"]:
            for vname, v in ev["validation"][m].items():
                rows.append([m + (" (chosen)" if m == chosen else ""), vname, v["n_corners"], f(v["dist_rms"], 3), f(v["dist_max"], 2),
                             f"{v['scale_ppm']:+.0f}", f(v["plane_rms"], 2), f(v["plane_max"], 2),
                             f"{v['depth_mean']:.0f} ({v['depth_min']:.0f}–{v['depth_max']:.0f})",
                             f"{v['depth_vs_pnp_mean']:+.2f} ({v['depth_vs_pnp_pct']:+.2f} %)",
                             f"{v['reproj_mean']:.2f} / {v['reproj_max']:.2f}", f"{v['dz_05']:.2f} / {v['dz_2']:.2f}"])
        L += ["**(a) Validation pose** (never used in calibration). All corner-to-corner distances vs. the nominal board:", "",
              table(["model", "pose", "corners", "dist RMS mm", "dist max mm", "scale ppm", "plane RMS mm", "plane max mm",
                     "Z mm (range)", "Z − Z_PnP mm", "reproj mean/max px", "pred. Δz 0.5/2 px (mm)"], rows), ""]
        v = ev["validation"][chosen][next(iter(ev["validation"][chosen]))]
        L += ["Error vs. corner separation (validation, chosen model):", "",
              table(["separation (mm)", "n", "RMS (mm)", "mean (mm)", "max |err| (mm)"],
                    [[k, b["n"], f(b["rms"], 3), f(b["mean"], 3), f(b["max"], 2)] for k, b in v["bins"].items()]), "",
              f"![validation error vs separation](vis/val_error_vs_separation{tag}.png)", ""]
        L += ["**(b) Leave-one-pose-out** (recalibrate intrinsics + stereo without pose k, evaluate pose k):", ""]
        for m, lo in ev["lopo"].items():
            rows = [[k, f(q["dist_rms"], 3), f(q["dist_max"], 2), f"{q['scale_ppm']:+.0f}", f(q["plane_rms"], 2),
                     f"{q['depth_vs_pnp_mean']:+.2f}", f(q["reproj_max"], 2), f(q["train_rms"], 2), f(q["baseline"], 2), f(q["fx"], 0)]
                    for k, q in lo["folds"].items()]
            o = lo["overall"]
            rows.append(["**overall**", f"**{f(o['dist_rms'],3)}**", f"**{f(o['dist_max'],2)}**", "", f(o["plane_rms"], 2),
                         f"RMS {f(o['depth_vs_pnp_rms'])}", "", "", f"spread {f(o['baseline_spread'])}", f"spread {f(o['fx_spread'],0)}"])
            L += [f"Model {m}" + (" (chosen)" if m == chosen else "") + ":", "",
                  table(["held-out pose", "dist RMS mm", "dist max mm", "scale ppm", "plane RMS mm", "Z − Z_PnP mm",
                         "reproj max px", "train intr. RMS px", "\\|T\\| mm", "fx"], rows), ""]
        L += [f"![LOPO error vs separation](vis/lopo_error_vs_separation{tag}.png)", ""]
        o = ev["lopo"][chosen]["overall"]
        L += [f"Board-distance error vs 10 mm target: validation max {f(v['dist_max'])} mm, LOPO max {f(o['dist_max'])} mm → "
              f"{pf(max(v['dist_max'], o['dist_max']) <= TARGET_MM)} *(on the board, inside the image band it covers)*.", ""]
    return "\n".join(L)


def section_scenes() -> str:
    path = os.path.join(OUT, "scenes_summary.json")
    if not os.path.exists(path):
        return ""
    sc = load_json("scenes_summary.json")
    L = ["# Step 7: marker scenes", "",
         f"Calibration used: `{sc['calib']}` (|T| {sc['baseline']:.2f} mm, f {sc['focal_px']:.0f} px). "
         "Markers DICT_4X4_50, 40 mm edge, CORNER_REFINE_SUBPIX; centre = mean of the 4 triangulated corners. "
         "Reference distances: `data/ground_truth.csv`.", ""]
    notes = os.path.join(ROOT, "report_notes_scenes.md")
    if os.path.exists(notes):
        with open(notes, encoding="utf-8") as fh:
            L += [fh.read().strip(), ""]
    L += ["## A/B consistency of each scene pair", "",
          table(["scene", "rectified row error mean / max (px)", "reproj. max (px)", "camera B vs calibration: pitch / roll (deg)",
                 "reproj. max after pitch/roll fit (px)", "marker-edge scale factor"],
                [[n, f"{s['row_err_mean']:.1f} / {s['row_err_max']:.1f}", f(s["reproj_max"]),
                  f"{s['tilt']['pitch_deg']:+.3f} / {s['tilt']['roll_deg']:+.3f}", f(s["tilt"]["reproj_max_after"]),
                  f"{s['edge_scale']:.4f}"] for n, s in sc["scenes"].items()]), "",
          "Calibration poses had a mean row error of about 1 px. The pitch/roll fit is a diagnostic only (rotation of camera B "
          "about its own centre); distances below use the calibrated R, T unless stated. The marker-edge scale factor is "
          "40 mm / median triangulated edge (markers with planarity < 0.5 mm): > 1 means stereo measures too small.", ""]
    for n, s in sc["scenes"].items():
        L += [f"## {n}", "", "Per marker (camera-A frame, mm). Edges should be 40.00, diagonals 56.57.", ""]
        rows = []
        for i, m in s["markers"].items():
            c, cm = m["centre"], m["centre_M"]
            rows.append([i, f"{c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f}", f"{cm[0]:.1f}, {cm[1]:.1f}, {cm[2]:.1f}",
                         ", ".join(f"{e:.2f}" for e in m["edges"]), ", ".join(f"{e:.2f}" for e in m["diags"]),
                         f(m["planarity"]), f"{m['reproj_max']:.1f}", f"{m['row_err_mean']:.1f}",
                         f"{m['dz_05']:.2f} / {m['dz_2']:.2f}", f"{m['tilt_deg']:.0f}",
                         f"{m['img_rows_A'][0]:.0f}–{m['img_rows_A'][1]:.0f}", f"{m['mono_vs_stereo']:.1f}"])
        L += [table(["id", "centre X, Y, Z", "rel. to midpoint M", "4 edges", "2 diagonals", "planarity", "reproj max px",
                     "row err px", "pred. Δz 0.5 / 2 px", "tilt to view (deg)", "rows in A (px)", "mono − stereo centre"], rows), ""]
        ref = s["in_ref"]
        if ref:
            c0 = s["markers"]["0"]["centre"]
            L += ["Positions relative to marker id 0 (mm): in id 0's own frame (x, y along its printed edges from its corner 0, "
                  "z out of the marker), and the plain offset in camera-A axes (x right, y down, z forward).", "",
                  table(["id", "x, y, z in id-0 frame", "Δ in camera-A axes"],
                        [[i, ", ".join(f"{v:.1f}" for v in q),
                          ", ".join(f"{v:.1f}" for v in np.array(s["markers"][i]["centre"]) - c0)] for i, q in ref.items()]), ""]
        rows = []
        for p in s["pairs"]:
            g = p["gt"] is not None
            rows.append([f"{p['id_a']}–{p['id_b']}", f(p["dist"], 1), f(p["dist_tilt_corrected"], 1), f(p["dist_edge_scaled"], 1),
                         f(p["mono"], 1), f"{p['gt']:.0f} ± {p['gt_unc']:.0f}" if g else "",
                         f"{p['err']:+.1f} ({p['err_pct']:+.1f} %)" if g else "", f"{p['mono_err']:+.1f}" if g else "",
                         f"{p['z_mean']:.0f}", f(p["along_view"]), p["verdict"]])
        L += ["Centre-to-centre distances (mm):", "",
              table(["pair", "stereo", "stereo, pitch/roll-corrected", "stereo × edge scale", "mono (A only)", "reference",
                     "stereo − ref", "mono − ref", "mean Z", "along-view fraction", "vs 10 mm"], rows), ""]
    if sc.get("repeat"):
        for k, rep in sc["repeat"].items():
            L += [f"## Repeatability: {k} (same layout)", "",
                  table(["pair", "Δ stereo", "Δ stereo × edge scale", "Δ mono"],
                        [[pp, f"{v['stereo']:+.2f}", f"{v['edge_scaled']:+.2f}", f"{v['mono']:+.2f}"] for pp, v in rep.items()]), ""]
        L += ["![repeatability](vis/scene_repeatability.png)", "", "![scene errors](vis/scene_errors.png)", "",
              "Images: `vis/markers_<scene>.jpg` (detections, red dot = corner 0), `vis/marker_reprojection_<scene>.jpg` "
              "(reprojection error ×20), `vis/rectified_<scene>.jpg`. Numbers: `results.csv`, `scenes_summary.json`.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=[""])
    tags = ap.parse_args().tags
    s0 = load_json(f"calib_summary{tags[0]}.json")
    stops = [t for t in tags if os.path.exists(os.path.join(OUT, f"STOP{t}.md"))]
    L = ["# Stereo calibration and triangulation report", "",
         f"Image size {s0['image_size'][0]} × {s0['image_size'][1]} px (W × H after EXIF orientation), all images identical. "
         f"Board ChArUco {BOARD.squares_x}×{BOARD.squares_y}, square {BOARD.square_mm} mm, marker {BOARD.marker_mm} mm, "
         f"{BOARD.dictionary_name}. Units: mm.", ""]
    if stops:
        L += ["## Status: STOPPED", ""]
        for t in stops:
            with open(os.path.join(OUT, f"STOP{t}.md"), encoding="utf-8") as fh:
                body = fh.read().replace("# STOPPED", "").strip().replace("## ", "#### ")
            L += [f"Run `{t or 'as shot'}`:", "", body, ""]
    notes = os.path.join(ROOT, "report_notes.md")
    if os.path.exists(notes):
        with open(notes, encoding="utf-8") as fh:
            L += [fh.read().strip(), ""]

    dg = s0["diagnostics"]
    L += ["## Raw-data checks (no calibration involved)", "",
          "Homography RMS: a flat board under a nearly distortion-free lens fits one homography to ≪ 1 px over the small area it covers. "
          "Vertical disparity: with a repeatable holder and a static scene it is nearly the same for every pair.", "",
          table(["pair", "homography RMS A / B (px)", "max A / B (px)", "mean x-disparity (px)", "mean y-disparity (px)", "y-disp. − median", "flags"],
                [[p, f"{r['homog_rms_A']:.2f} / {r['homog_rms_B']:.2f}", f"{r['homog_max_A']:.1f} / {r['homog_max_B']:.1f}",
                  f(r["disp_x"], 1), f(r["disp_y"], 1), f"{r['disp_y_dev']:+.1f}",
                  ", ".join(x for x, c in (("moved between A/B", r["moved_between_A_B"]), ("board not flat", r["board_not_flat"])) if c)]
                 for p, r in dg.items()]), "",
          "Corner coverage of all calibration images (portrait frame):", "", "![coverage](vis/calib_corner_coverage.png)", ""]
    for t in tags:
        L += [section_run(t), ""]
    L += [section_scenes(), ""]
    L += ["## Files", "",
          "- `stereo_calib.yaml`: as-shot calibration (chosen model); `stereo_calib_<model>[_tag].yaml`: every model/run.",
          "- `calib_summary[_tag].json`, `eval_summary[_tag].json`: all numbers in this report.",
          "- `vis/charuco_*.jpg` detections, `vis/rectified_*.jpg` rectified pairs with rows, `vis/reprojection_*.jpg` "
          "reprojection of triangulated corners (error ×40), `vis/*_error_vs_separation*.png` plots.", ""]
    with open(os.path.join(OUT, "report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))
    print("wrote", os.path.join(OUT, "report.md"))


if __name__ == "__main__":
    main()
