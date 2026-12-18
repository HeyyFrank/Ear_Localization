"""Step 1-4: loading, intrinsics, stereo extrinsics, holder repeatability, rectification.

    python calibrate.py

Detects ChArUco corners in data/calib, calibrates both distortion models, runs leave-one-pose-out
(evaluate.lopo) to pick the model, then writes output/stereo_calib.yaml (+ one yaml per model),
output/calib_summary.json and visualisations in output/vis/.
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

from common import (BOARD, NOMINAL_BASELINE_MM, OUT, VIS, CharucoDet, StopCondition, board_points,
                    check_image_sizes, common_ids, detect_charuco, downscale, find_pairs, load_color, load_gray,
                    log, make_charuco_detector, rot_angle_axis, save_json, setup_logging, write_stop)
from triangulate import StereoRig

MODELS = {
    # name: (flags, description)
    "k1k2p1p2": (cv2.CALIB_FIX_K3, "Model 1: k1, k2, p1, p2 (k3 fixed at 0)"),
    "k1k2p1p2k3": (0, "Model 2: k1, k2, p1, p2, k3"),
}
CRIT = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-12)
MIN_CORNERS = 12

# Gates. Original spec: intrinsic RMS 1 px, row error 1 px. Relaxed on 2026-12-17 by decision of the project owner:
# with the 9x7/20 mm board the residual ~1.5 px is corner noise from the print (smeared square edges), while the held-out
# 3D error is <= 0.9 mm (validation) / 3.4 mm (LOPO) against a 10 mm target.
STOP_INTRINSIC_RMS = 2.0
STOP_BASELINE_DEV = 3.0
STOP_ROW_ERR = 1.5


# ============================================================================================ detection
def detect_folder(folder: str, prefix: str, board, detector) -> tuple[dict, dict[str, tuple[str, str]]]:
    pairs = find_pairs(folder, prefix)
    dets: dict[str, dict[str, CharucoDet]] = {}
    for name, (pa, pb) in pairs.items():
        dets[name] = {"A": detect_charuco(load_gray(pa), detector), "B": detect_charuco(load_gray(pb), detector)}
        log.info("%s: %d corners in A, %d in B, %d common", name, len(dets[name]["A"].ids), len(dets[name]["B"].ids),
                 len(common_ids(dets[name]["A"], dets[name]["B"])[0]))
    return dets, pairs


# ============================================================================================ intrinsics
def calibrate_intrinsics(dets: dict, poses: list[str], model: str, size, board) -> dict:
    """Single-camera calibration on all A and B views of `poses` (same physical camera)."""
    obj, img, names = [], [], []
    for p in poses:
        for s in "AB":
            d = dets[p][s]
            if len(d.ids) < MIN_CORNERS:
                continue
            obj.append(board_points(board, d.ids).astype(np.float32))
            img.append(d.corners.astype(np.float32).reshape(-1, 1, 2))
            names.append(f"{p}_{s}")
    flags = MODELS[model][0]
    rms, K, D, rvecs, tvecs, std_i, std_e, per_view = cv2.calibrateCameraExtended(
        obj, img, size, None, None, flags=flags, criteria=CRIT)
    std_i = std_i.ravel()
    labels = ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"]
    return dict(model=model, rms=float(rms), K=K, D=D.ravel()[:5], views=names,
                per_view=dict(zip(names, per_view.ravel().tolist())),
                std=dict(zip(labels, std_i[:9].tolist())),
                rvecs=[r.ravel() for r in rvecs], tvecs=[t.ravel() for t in tvecs],
                n_points=int(sum(len(o) for o in obj)))


# ============================================================================================ stereo
def stereo_points(dets: dict, poses: list[str], board):
    obj, ia, ib, used = [], [], [], []
    for p in poses:
        ids, ca, cb = common_ids(dets[p]["A"], dets[p]["B"])
        if len(ids) < MIN_CORNERS:
            continue
        obj.append(board_points(board, ids).astype(np.float32))
        ia.append(ca.astype(np.float32).reshape(-1, 1, 2))
        ib.append(cb.astype(np.float32).reshape(-1, 1, 2))
        used.append(p)
    return obj, ia, ib, used


def calibrate_stereo(dets: dict, poses: list[str], K, D, size, board) -> dict:
    obj, ia, ib, used = stereo_points(dets, poses, board)
    R0, T0 = np.eye(3), np.zeros((3, 1))
    out = cv2.stereoCalibrateExtended(obj, ia, ib, K.copy(), D.copy(), K.copy(), D.copy(), size, R0, T0,
                                      flags=cv2.CALIB_FIX_INTRINSIC, criteria=CRIT)
    rms, _, _, _, _, R, T, E, F, rvecs, tvecs, per_view = out
    ang, axis = rot_angle_axis(R)
    return dict(rms=float(rms), R=R, T=T.ravel(), E=E, F=F, poses=used,
                per_view={p: per_view[i].tolist() for i, p in enumerate(used)},
                rot_deg=ang, rot_axis=axis, baseline=float(np.linalg.norm(T)),
                n_points=int(sum(len(o) for o in obj)))


def calibrate_all(dets: dict, poses: list[str], model: str, size, board, stereo_skip=()) -> dict:
    """Intrinsics from every view of `poses`; stereo from the poses not in `stereo_skip` (pairs that moved
    between A and B are still valid single views, but useless for the A->B transform)."""
    intr = calibrate_intrinsics(dets, poses, model, size, board)
    st = calibrate_stereo(dets, [p for p in poses if p not in stereo_skip], intr["K"], intr["D"], size, board)
    return dict(intr=intr, stereo=st)


def make_rig(cal: dict, size) -> StereoRig:
    K, D = cal["intr"]["K"], cal["intr"]["D"]
    R, T = cal["stereo"]["R"], cal["stereo"]["T"]
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(K, D, K, D, size, R, np.asarray(T, np.float64).reshape(3, 1), flags=cv2.CALIB_ZERO_DISPARITY,
                                                      alpha=0)
    return StereoRig(K, D, K, D, R, T, size, dict(R1=R1, R2=R2, P1=P1, P2=P2, Q=Q))


# ============================================================================================ holder repeatability
def pnp(board, det: CharucoDet, K, D):
    obj = board_points(board, det.ids)
    ok, rv, tv = cv2.solvePnP(obj, det.corners, K, D, flags=cv2.SOLVEPNP_IPPE)
    rv, tv = cv2.solvePnPRefineLM(obj, det.corners, K, D, rv, tv)
    return cv2.Rodrigues(rv)[0], tv.ravel()


def holder_repeatability(dets: dict, poses: list[str], K, D, R, T, board) -> dict:
    rows = {}
    for p in poses:
        Ra, ta = pnp(board, dets[p]["A"], K, D)
        Rb, tb = pnp(board, dets[p]["B"], K, D)
        Rab = Rb @ Ra.T
        tab = tb - Rab @ ta
        dR = rot_angle_axis(Rab @ R.T)[0]
        rows[p] = dict(T=tab, norm=float(np.linalg.norm(tab)), rot_deg=rot_angle_axis(Rab)[0],
                       dev_mm=float(np.linalg.norm(tab - T)), dev_deg=dR, board_depth=float(ta[2]))
    Ts = np.array([r["T"] for r in rows.values()])
    dev = np.array([r["dev_mm"] for r in rows.values()])
    ddeg = np.array([r["dev_deg"] for r in rows.values()])
    return dict(per_pose=rows, T_mean=Ts.mean(0), T_std=Ts.std(0, ddof=1), norm_std=float(np.std([r["norm"] for r in rows.values()], ddof=1)),
                dev_mm_mean=float(dev.mean()), dev_mm_max=float(dev.max()),
                dev_deg_mean=float(ddeg.mean()), dev_deg_max=float(ddeg.max()))


# ============================================================================================ rectification check
def row_errors(rig: StereoRig, dets: dict, poses: list[str]) -> dict:
    out, allerr = {}, []
    for p in poses:
        ids, ca, cb = common_ids(dets[p]["A"], dets[p]["B"])
        ra, rb = rig.rectify_points(ca, cb)
        e = np.abs(ra[:, 1] - rb[:, 1])
        out[p] = dict(mean=float(e.mean()), max=float(e.max()), signed_mean=float((ra[:, 1] - rb[:, 1]).mean()), n=len(e))
        allerr.append(e)
    allerr = np.concatenate(allerr)
    return dict(per_pose=out, mean=float(allerr.mean()), max=float(allerr.max()))


# ============================================================================================ outputs
def write_yaml(path: str, rig: StereoRig, cal: dict, size, model: str, extra_rms: dict):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_WRITE)
    fs.write("image_size", np.array(size, np.int32).reshape(1, 2))  # width, height (after EXIF orientation)
    fs.write("K1", rig.K1); fs.write("D1", rig.D1.reshape(1, -1))
    fs.write("K2", rig.K2); fs.write("D2", rig.D2.reshape(1, -1))
    fs.write("R", rig.R); fs.write("T", rig.T.reshape(3, 1))
    fs.write("E", cal["stereo"]["E"]); fs.write("F", cal["stereo"]["F"])
    for k in ("R1", "R2", "P1", "P2", "Q"):
        fs.write(k, rig.rect[k])
    fs.write("distortion_model", model)
    fs.write("board_squares_x", BOARD.squares_x); fs.write("board_squares_y", BOARD.squares_y)
    fs.write("board_square_mm", BOARD.square_mm); fs.write("board_marker_mm", BOARD.marker_mm)
    fs.write("board_dictionary", BOARD.dictionary_name)
    fs.write("rms_intrinsic_px", cal["intr"]["rms"]); fs.write("rms_stereo_px", cal["stereo"]["rms"])
    for k, v in extra_rms.items():
        fs.write(k, float(v))
    fs.write("units", "mm"); fs.write("convention", "X_B = R * X_A + T; points in camera-A frame")
    fs.release()


def vis_detections(pairs, dets, tag):
    for name, (pa, pb) in pairs.items():
        tiles = []
        for s, path in (("A", pa), ("B", pb)):
            img = load_color(path)
            d = dets[name][s]
            for mc in d.marker_corners:
                cv2.polylines(img, [np.int32(mc.reshape(-1, 2))], True, (255, 160, 0), 6)
            for i, c in zip(d.ids, d.corners):
                cv2.circle(img, tuple(np.int32(c)), 16, (0, 0, 255), 5)
                cv2.putText(img, str(i), tuple(np.int32(c + [18, -18])), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 4)
            cv2.putText(img, f"{name}_{s}: {len(d.ids)} corners", (60, 160), cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 255, 0), 10)
            tiles.append(downscale(img, 1400)[0])
        cv2.imwrite(os.path.join(VIS, f"charuco_{tag}_{name}.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])


def vis_coverage(dets, poses, size):
    w, h = size
    s = 1000 / h
    img = np.full((int(h * s), int(w * s), 3), 255, np.uint8)
    colors = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75),
              (227, 119, 194), (127, 127, 127), (188, 189, 34), (23, 190, 207)]
    for k, p in enumerate(poses):
        for sd, mk in (("A", cv2.MARKER_CROSS), ("B", cv2.MARKER_TILTED_CROSS)):
            for c in dets[p][sd].corners:
                cv2.drawMarker(img, tuple(np.int32(c * s)), colors[k % len(colors)][::-1], mk, 8, 1)
    cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (0, 0, 0), 2)
    cv2.imwrite(os.path.join(VIS, "calib_corner_coverage.png"), img)


def vis_rectified(rig: StereoRig, pairs: dict, name: str, size, n_lines: int = 30, tag: str = ""):
    pa, pb = pairs[name]
    maps = []
    for K, D, Rr, P in ((rig.K1, rig.D1, rig.rect["R1"], rig.rect["P1"]), (rig.K2, rig.D2, rig.rect["R2"], rig.rect["P2"])):
        maps.append(cv2.initUndistortRectifyMap(K, D, Rr, P, size, cv2.CV_32FC1))
    ra = cv2.remap(load_color(pa), *maps[0], cv2.INTER_LINEAR)
    rb = cv2.remap(load_color(pb), *maps[1], cv2.INTER_LINEAR)
    pair = np.hstack([ra, rb])
    h = pair.shape[0]
    for y in np.linspace(0, h - 1, n_lines + 2)[1:-1]:
        cv2.line(pair, (0, int(y)), (pair.shape[1] - 1, int(y)), (0, 255, 0), 3)
    cv2.imwrite(os.path.join(VIS, f"rectified_{name}{tag}.jpg"), downscale(pair, 2400)[0], [cv2.IMWRITE_JPEG_QUALITY, 85])


# ============================================================================================ data diagnostics
def pair_diagnostics(dets: dict) -> dict:
    """Calibration-free checks on the raw detections.

    * homography RMS per view: a flat board seen by a near-distortion-free camera fits a homography to well
      below 1 px over the small area it covers; several px means the board is not flat (or blur/misdetection).
    * mean vertical disparity yB - yA per pair: with a repeatable holder this is nearly the same for every
      pair (it comes from the small A/B rotation); an outlier means the board or the phone moved between A and B.
    """
    out = {}
    board = BOARD.make()
    for p in sorted(dets):
        row = {}
        for s in "AB":
            d = dets[p][s]
            G = board_points(board, d.ids)[:, :2]
            H, _ = cv2.findHomography(G, d.corners, 0)
            e = np.linalg.norm(cv2.perspectiveTransform(G.reshape(-1, 1, 2), H).reshape(-1, 2) - d.corners, axis=1)
            row[f"homog_rms_{s}"] = float(np.sqrt((e ** 2).mean()))
            row[f"homog_max_{s}"] = float(e.max())
        ids, ca, cb = common_ids(dets[p]["A"], dets[p]["B"])
        row["disp_x"] = float((cb - ca)[:, 0].mean())
        row["disp_y"] = float((cb - ca)[:, 1].mean())
        out[p] = row
    med = float(np.median([r["disp_y"] for r in out.values()]))
    for r in out.values():
        r["disp_y_dev"] = r["disp_y"] - med
        r["moved_between_A_B"] = bool(abs(r["disp_y"] - med) > 10.0)
        r["board_not_flat"] = bool(max(r["homog_rms_A"], r["homog_rms_B"]) > 1.0)
    return out


# ============================================================================================ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exclude", nargs="*", default=[], help="calibration poses to leave out completely, e.g. pose01")
    ap.add_argument("--keep-moved", action="store_true",
                    help="also use pairs flagged as 'moved between A and B' for the stereo step (default: intrinsics only)")
    args = ap.parse_args()
    tag = ("_excl-" + "-".join(sorted(args.exclude))) if args.exclude else ""
    setup_logging()
    board = BOARD.make()
    detector = make_charuco_detector(board)

    calib_pairs = find_pairs("calib", "pose")
    val_pairs = find_pairs("validate", "val")
    scene_pairs = find_pairs("scenes", "scene")
    all_paths = [p for d in (calib_pairs, val_pairs, scene_pairs) for ab in d.values() for p in ab]
    try:
        size = check_image_sizes(all_paths)
    except StopCondition as e:
        write_stop(e)
        return 2

    dets, _ = detect_folder("calib", "pose", board, detector)
    vdets, _ = detect_folder("validate", "val", board, detector)
    diagnostics = pair_diagnostics(dets) | pair_diagnostics(vdets)
    for p, r in diagnostics.items():
        log.info("%s: homography RMS A %.2f / B %.2f px, vertical disparity %.1f px (dev %+.1f)%s%s", p, r["homog_rms_A"],
                 r["homog_rms_B"], r["disp_y"], r["disp_y_dev"], "  <-- MOVED between A and B?" if r["moved_between_A_B"] else "",
                 "  <-- board not flat?" if r["board_not_flat"] else "")
    for p in args.exclude:
        dets.pop(p)
    poses = sorted(dets)
    stereo_skip = [] if args.keep_moved else [p for p in poses if diagnostics[p]["moved_between_A_B"]]
    stereo_poses = [p for p in poses if p not in stereo_skip]
    log.info("Calibration poses used: %s (intrinsics); stereo excludes %s (moved between A and B)", poses, stereo_skip or "none")
    if not tag:
        vis_detections(calib_pairs, dets, "calib")
        vis_detections(val_pairs, vdets, "val")
        vis_coverage(dets, poses, size)

    diag = float(np.hypot(*size))
    from evaluate import lopo  # local import: evaluate imports this module

    results = {}
    for model in MODELS:
        cal = calibrate_all(dets, poses, model, size, board, stereo_skip)
        rig = make_rig(cal, size)
        rep = holder_repeatability(dets, stereo_poses, rig.K1, rig.D1, rig.R, rig.T, board)
        rows = row_errors(rig, dets, stereo_poses)
        vrows = row_errors(rig, vdets, sorted(vdets))
        moved_rows = row_errors(rig, dets, stereo_skip) if stereo_skip else None
        folds = lopo(dets, poses, model, size, board, stereo_skip)
        folds.pop("_sep"); folds.pop("_err")
        results[model] = dict(cal=cal, rig=rig, repeat=rep, rows=rows, val_rows=vrows, moved_rows=moved_rows, lopo=folds)
        K = cal["intr"]["K"]
        log.info("[%s] intrinsic RMS %.3f px, fx %.1f fy %.1f (%.3f x diag), stereo RMS %.3f px, |T| %.2f mm, "
                 "rot %.3f deg, rect rows mean %.3f max %.3f px, LOPO dist RMS %.3f mm",
                 model, cal["intr"]["rms"], K[0, 0], K[1, 1], K[0, 0] / diag, cal["stereo"]["rms"],
                 cal["stereo"]["baseline"], cal["stereo"]["rot_deg"], rows["mean"], rows["max"], folds["overall"]["dist_rms"])

    # ---- model choice: leave-one-pose-out 3D distance RMS (not calibration RMS)
    chosen = min(MODELS, key=lambda m: results[m]["lopo"]["overall"]["dist_rms"])
    a, b = (results[m]["lopo"]["overall"]["dist_rms"] for m in MODELS)
    if abs(a - b) / min(a, b) < 0.05:
        chosen = "k1k2p1p2"  # within 5 %: prefer the simpler model
    log.info("Chosen distortion model: %s", chosen)

    for model, r in results.items():
        write_yaml(os.path.join(OUT, f"stereo_calib_{model}{tag}.yaml"), r["rig"], r["cal"], size, model,
                   {"lopo_dist_rms_mm": r["lopo"]["overall"]["dist_rms"]})
    best = results[chosen]
    write_yaml(os.path.join(OUT, f"stereo_calib{tag}.yaml"), best["rig"], best["cal"], size, chosen,
               {"lopo_dist_rms_mm": best["lopo"]["overall"]["dist_rms"]})

    for p in poses[:1] + [p for p in poses if diagnostics[p]["moved_between_A_B"]][:1]:
        vis_rectified(best["rig"], calib_pairs, p, size, tag=tag)
    for v in val_pairs:
        vis_rectified(best["rig"], val_pairs, v, size, tag=tag)

    summary = dict(image_size=size, diag_px=diag, poses=poses, excluded=args.exclude, stereo_excluded=stereo_skip, chosen=chosen, diagnostics=diagnostics,
                   detections={f"{p}_{s}": len(dets[p][s].ids) for p in poses for s in "AB"} |
                              {f"{p}_{s}": len(vdets[p][s].ids) for p in vdets for s in "AB"},
                   models={m: dict(intr={k: v for k, v in r["cal"]["intr"].items() if k not in ("rvecs", "tvecs")},
                                   stereo=r["cal"]["stereo"], repeat=r["repeat"], rows=r["rows"],
                                   val_rows=r["val_rows"], moved_rows=r["moved_rows"], lopo=r["lopo"], rect_f=r["rig"].focal_px)
                           for m, r in results.items()})
    save_json(summary, f"calib_summary{tag}.json")

    # ---- stop conditions (checked on the chosen model)
    ci, cs = best["cal"]["intr"], best["cal"]["stereo"]
    checks = []
    if ci["rms"] > STOP_INTRINSIC_RMS:
        checks.append(StopCondition(f"Intrinsic RMS > {STOP_INTRINSIC_RMS:g} px", f"RMS = {ci['rms']:.3f} px. Likely causes: motion blur, "
                      "board not flat, wrong board parameters, or focus/zoom changed. Reshoot with the board flat and the phone steady."))
    if abs(cs["baseline"] - NOMINAL_BASELINE_MM) > STOP_BASELINE_DEV:
        checks.append(StopCondition("|T| differs from 80 mm by > 3 mm", f"|T| = {cs['baseline']:.2f} mm. Likely causes: wrong printed "
                      "square size (print scaling), the phone moved in the cradle, or a wrong focal length (too little board tilt)."))
    row_err = max(best["rows"]["mean"], best["val_rows"]["mean"])
    if row_err > STOP_ROW_ERR:
        checks.append(StopCondition(f"Rectified row error > {STOP_ROW_ERR:g} px", f"mean |yA-yB| = {best['rows']['mean']:.3f} px on the calibration "
                      f"poses, {best['val_rows']['mean']:.3f} px on the validation pose. Likely causes: "
                      "the scene/board moved between A and B, or a poor R estimate. Reshoot static pairs."))
    stop_file = os.path.join(OUT, f"STOP{tag}.md")
    if checks:
        write_stop(checks, stop_file)
        return 3
    if os.path.exists(stop_file):
        os.remove(stop_file)
    log.info("Calibration done; wrote %s", os.path.join(OUT, "stereo_calib.yaml"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
