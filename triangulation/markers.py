"""Step 7: ArUco marker triangulation in the scene pairs.

    python markers.py [--calib output/stereo_calib.yaml]

For every data/scenes/sceneNN_{A,B}.jpg:
  - detect DICT_4X4_50 markers in A and B (CORNER_REFINE_SUBPIX), match by id, triangulate the 4 corners;
  - marker centre = mean of the 4 triangulated corners;
  - self-checks (no ground truth needed): 4 edges (40 mm), 2 diagonals (56.6 mm), planarity, reprojection residuals,
    rectified row error |yA - yB|;
  - position in camera A, relative to the baseline midpoint M, depth Z and predicted dz;
  - every centre-to-centre distance; compared with data/ground_truth.csv where a row exists
    (optional column uncertainty_mm = how well the reference distance itself is known);
  - monocular reference: pose of each marker from image A alone (solvePnP IPPE_SQUARE + LM);
  - all markers in the frame of the reference marker (id 0).
Writes output/results.csv, output/scenes_summary.json, plots and images in output/vis/.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import os
import sys
import warnings

import cv2
import numpy as np

from common import (MARKER_DICT, MARKER_EDGE_MM, OUT, REFERENCE_MARKER_ID, ROOT, VIS, check_image_sizes, downscale,
                    find_pairs, load_color, load_gray, log, save_json, setup_logging)
from triangulate import StereoRig, kabsch, plane_fit

TARGET_MM = 10.0
ROW_ERR_FLAG_PX = 3.0          # rectified |yA-yB| above this: A/B pair not consistent with the calibration
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C1, C2 = "#257de0", "#f47230"

S = MARKER_EDGE_MM / 2
# ArUco corner order TL, TR, BR, BL; marker frame: x right, y up, z out of the marker (towards the viewer)
MARKER_OBJ = np.array([[-S, S, 0], [S, S, 0], [S, -S, 0], [-S, -S, 0]], np.float64)


# ============================================================================================ detection
def make_marker_detector() -> cv2.aruco.ArucoDetector:
    dp = cv2.aruco.DetectorParameters()
    dp.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    dp.cornerRefinementWinSize = 7
    dp.cornerRefinementMaxIterations = 100
    dp.cornerRefinementMinAccuracy = 0.01
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(MARKER_DICT), dp)


def detect_markers(gray: np.ndarray, det: cv2.aruco.ArucoDetector) -> dict[int, np.ndarray]:
    corners, ids, _ = det.detectMarkers(gray)
    out = {}
    if ids is None:
        return out
    for i, c in zip(ids.ravel().tolist(), corners):
        if i in out:
            log.warning("marker id %d detected twice; keeping the larger one", i)
            if cv2.contourArea(c.reshape(-1, 2).astype(np.float32)) < cv2.contourArea(out[i].astype(np.float32)):
                continue
        out[i] = c.reshape(4, 2).astype(np.float64)
    return out


# ============================================================================================ per marker
def marker_checks(X: np.ndarray) -> dict:
    """X: (4,3) triangulated corners TL,TR,BR,BL."""
    edges = np.linalg.norm(X - np.roll(X, -1, 0), axis=1)
    diags = np.array([np.linalg.norm(X[0] - X[2]), np.linalg.norm(X[1] - X[3])])
    _, _, pres = plane_fit(X)
    R, t, _, fit_rms = kabsch(MARKER_OBJ, X)
    return dict(edges=edges, diags=diags, edge_err=edges - MARKER_EDGE_MM, diag_err=diags - MARKER_EDGE_MM * np.sqrt(2),
                planarity=float(np.abs(pres).max()), square_fit_rms=fit_rms, R=R, t=t)


def mono_pose(pA: np.ndarray, K, D):
    ok, rv, tv = cv2.solvePnP(MARKER_OBJ, pA, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    rv, tv = cv2.solvePnPRefineLM(MARKER_OBJ, pA, K, D, rv, tv)
    proj = cv2.projectPoints(MARKER_OBJ, rv, tv, K, D)[0].reshape(-1, 2)
    return cv2.Rodrigues(rv)[0], tv.ravel(), float(np.linalg.norm(proj - pA, axis=1).max())


def estimate_b_tilt(rig: StereoRig, pA: np.ndarray, pB: np.ndarray) -> dict:
    """Diagnostic: how far is camera B rotated (about its own centre) from the calibrated pose in this pair?

    Only pitch (about x) and roll (about z) are fitted: they cause vertical disparity, which the scene itself
    reveals. Yaw (about y) mostly changes horizontal disparity, i.e. depth scale, and cannot be separated from
    depth without a known reference in the scene, so it is not estimated here.
    """
    from scipy.optimize import least_squares

    def rig_for(p):  # p = (pitch, roll) in mrad: well-scaled steps, the inner triangulation is itself iterative
        Rc = cv2.Rodrigues(np.array([p[0], 0.0, p[1]]) * 1e-3)[0]
        return StereoRig(rig.K1, rig.D1, rig.K2, rig.D2, Rc @ rig.R, Rc @ rig.T, rig.image_size)

    def fun(p):
        r = rig_for(p)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            X = r.triangulate(pA, pB).points
        return np.concatenate([(r.project_a(X) - pA).ravel(), (r.project_b(X) - pB).ravel()])

    def jac(p, h=0.05):  # central differences with a fixed step (a tiny step drowns in the inner solver's tolerance)
        return np.stack([(fun(p + e) - fun(p - e)) / (2 * h) for e in h * np.eye(2)], 1)

    sol = least_squares(fun, np.zeros(2), jac=jac)
    r = sol.fun.reshape(2, -1, 2)
    return dict(pitch_deg=float(np.degrees(sol.x[0] * 1e-3)), roll_deg=float(np.degrees(sol.x[1] * 1e-3)),
                reproj_max_after=float(np.linalg.norm(r, axis=2).max()),
                reproj_rms_after=float(np.sqrt((r ** 2).sum(2).mean())), rig=rig_for(sol.x))


def load_ground_truth(path: str) -> dict:
    gt = {}
    if not os.path.exists(path):
        log.warning("no %s: distances are reported without a reference", path)
        return gt
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if not (r.get("distance_mm") or "").strip():
                continue
            a, b = sorted((int(r["id_a"]), int(r["id_b"])))
            u = (r.get("uncertainty_mm") or "").strip()
            gt[(r["scene"].strip(), a, b)] = dict(d=float(r["distance_mm"]), u=float(u) if u else 0.0,
                                                  notes=(r.get("notes") or "").strip())
    return gt


def evaluate_scene(rig: StereoRig, name: str, mA: dict, mB: dict, gt: dict) -> dict:
    ids = sorted(set(mA) & set(mB))
    only = sorted(set(mA) ^ set(mB))
    if only:
        log.warning("%s: ids seen in one view only: %s", name, only)
    pA = np.vstack([mA[i] for i in ids])
    pB = np.vstack([mB[i] for i in ids])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", RuntimeWarning)
        res = rig.triangulate(pA, pB)
    for x in w:
        log.warning("%s: %s", name, x.message)
    rA, rB = rig.rectify_points(pA, pB)
    row = rA[:, 1] - rB[:, 1]
    rp = res.resid_px
    dz05, dz2 = res.dz(0.5), res.dz(2.0)
    M = rig.midpoint

    markers = {}
    for k, i in enumerate(ids):
        sl = slice(4 * k, 4 * k + 4)
        X = res.points[sl]
        c = X.mean(0)
        chk = marker_checks(X)
        Rm, tm, mono_px = mono_pose(mA[i], rig.K1, rig.D1)
        markers[i] = dict(
            corners=X, centre=c, centre_M=c - M, Z=float(c[2]), dist_from_A=float(np.linalg.norm(c)),
            dz_05=float(dz05[sl].mean()), dz_2=float(dz2[sl].mean()),
            reproj_max=float(rp[sl].max()), reproj_mean=float(rp[sl].mean()),
            row_err_mean=float(np.abs(row[sl]).mean()), row_err_signed=float(row[sl].mean()),
            edge_px_A=float(np.linalg.norm(mA[i] - np.roll(mA[i], -1, 0), axis=1).mean()),
            img_rows_A=(float(mA[i][:, 1].min()), float(mA[i][:, 1].max())),
            tilt_deg=float(np.degrees(np.arccos(abs(chk["R"][:, 2] @ (-c / np.linalg.norm(c)))))),
            mono_centre=tm, mono_R=Rm, mono_reproj_max=mono_px, mono_vs_stereo=float(np.linalg.norm(tm - c)),
            **chk)

    # all markers in the frame of the reference marker (pose from its 4 triangulated corners)
    in_ref = {}
    if REFERENCE_MARKER_ID in markers:
        R0, t0 = markers[REFERENCE_MARKER_ID]["R"], markers[REFERENCE_MARKER_ID]["t"]
        for i, m in markers.items():
            in_ref[i] = R0.T @ (m["centre"] - t0)
    else:
        log.warning("%s: reference marker id %d not seen in both views", name, REFERENCE_MARKER_ID)

    # cross-check of the depth scale with the printed marker size (NOT independent of the prints; diagnostic only)
    good = [i for i in ids if markers[i]["planarity"] < 0.5 and markers[i]["reproj_max"] <= np.median([m["reproj_max"] for m in markers.values()]) * 2]
    edge_scale = MARKER_EDGE_MM / float(np.median(np.concatenate([markers[i]["edges"] for i in good])))
    tilt = estimate_b_tilt(rig, pA, pB)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        Xt = tilt.pop("rig").triangulate(pA, pB).points
    ct = {i: Xt[4 * k:4 * k + 4].mean(0) for k, i in enumerate(ids)}

    pairs = []
    for a, b in itertools.combinations(ids, 2):
        ca, cb = markers[a]["centre"], markers[b]["centre"]
        d = cb - ca
        dist = float(np.linalg.norm(d))
        view = (ca + cb) / 2
        view /= np.linalg.norm(view)
        along = float(abs(d @ view) / dist)
        mono = float(np.linalg.norm(markers[b]["mono_centre"] - markers[a]["mono_centre"]))
        g = gt.get((name, a, b))
        p = dict(id_a=a, id_b=b, dist=dist, mono=mono, mono_minus_stereo=mono - dist,
                 dist_tilt_corrected=float(np.linalg.norm(ct[b] - ct[a])), dist_edge_scaled=dist * edge_scale,
                 z_mean=float((ca[2] + cb[2]) / 2), along_view=along,
                 dz_pred_05=float(np.hypot(markers[a]["dz_05"], markers[b]["dz_05"]) * along),
                 gt=None, gt_unc=None, err=None, err_pct=None, mono_err=None, verdict="no reference")
        if g:
            err, merr = dist - g["d"], mono - g["d"]
            p.update(gt=g["d"], gt_unc=g["u"], err=err, err_pct=100 * err / g["d"], mono_err=merr, gt_notes=g["notes"])
            if abs(err) + g["u"] <= TARGET_MM:
                p["verdict"] = "PASS"
            elif abs(err) <= TARGET_MM + g["u"]:
                p["verdict"] = "consistent (reference too rough to decide)"
            else:
                p["verdict"] = "FAIL"
        pairs.append(p)
    return dict(ids=ids, only_one_view=only, markers=markers, in_ref=in_ref, pairs=pairs, tilt=tilt,
                edge_scale=edge_scale, edge_scale_markers=good,
                row_err_mean=float(np.abs(row).mean()), row_err_max=float(np.abs(row).max()),
                reproj_max=float(rp.max()), pA=pA, pB=pB, res=res)


# ============================================================================================ outputs
def write_results_csv(scenes: dict, rig: StereoRig, path: str):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["record", "scene", "id", "id_b",
                    "X_A_mm", "Y_A_mm", "Z_A_mm", "X_M_mm", "Y_M_mm", "Z_M_mm", "x_ref0_mm", "y_ref0_mm", "z_ref0_mm",
                    "edge_mean_mm", "edge_maxerr_mm", "diag_maxerr_mm", "planarity_mm", "reproj_max_px", "row_err_px",
                    "dz_0.5px_mm", "dz_2px_mm",
                    "dist_stereo_mm", "dist_mono_mm", "dist_ref_mm", "ref_uncertainty_mm", "err_stereo_mm", "err_stereo_pct",
                    "err_mono_mm", "along_view_fraction", "verdict"])
        r6 = lambda v: "" if v is None else f"{v:.3f}"
        for name, s in scenes.items():
            for i, m in s["markers"].items():
                q = s["in_ref"].get(i)
                w.writerow(["marker", name, i, "", *map(r6, m["centre"]), *map(r6, m["centre_M"]),
                            *(map(r6, q) if q is not None else ["", "", ""]),
                            r6(m["edges"].mean()), r6(np.abs(m["edge_err"]).max()), r6(np.abs(m["diag_err"]).max()),
                            r6(m["planarity"]), r6(m["reproj_max"]), r6(m["row_err_mean"]), r6(m["dz_05"]), r6(m["dz_2"]),
                            *[""] * 9])
            for p in s["pairs"]:
                w.writerow(["pair", name, p["id_a"], p["id_b"], *[""] * 9, *[""] * 8,
                            r6(p["dist"]), r6(p["mono"]), r6(p["gt"]), r6(p["gt_unc"]), r6(p["err"]), r6(p["err_pct"]),
                            r6(p["mono_err"]), r6(p["along_view"]), p["verdict"]])


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=8)


def plot_scenes(scenes: dict, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.0), dpi=150)
    # (1) self-check: edge + diagonal errors vs depth (exact reference: printed 40 mm marker)
    ax = axs[0]
    for (name, s), col in zip(scenes.items(), (C1, C2)):
        Z = [m["Z"] for m in s["markers"].values() for _ in range(6)]
        e = [v for m in s["markers"].values() for v in (*m["edge_err"], *m["diag_err"])]
        ax.scatter(np.array(Z) / 10, e, s=18, color=col, edgecolors="white", linewidths=0.8, label=name, zorder=3)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("Marker depth Z (cm)", color=INK, fontsize=9)
    ax.set_ylabel("Edge / diagonal error (mm)", color=INK, fontsize=9)
    ax.set_title("Marker self-check (reference: 40 mm print)", color=INK, fontsize=10, loc="left")
    # (2) distance error vs depth, with the reference uncertainty as error bars
    for ax, key, xl in ((axs[1], "z_mean", "Mean depth of the pair (cm)"),
                        (axs[2], "along_view", "Fraction of separation along the viewing direction")):
        for (name, s), col in zip(scenes.items(), (C1, C2)):
            ps = [p for p in s["pairs"] if p["err"] is not None]
            x = np.array([p[key] for p in ps]) / (10 if key == "z_mean" else 1)
            ax.errorbar(x, [p["err"] for p in ps], yerr=[p["gt_unc"] for p in ps], fmt="o", ms=5, color=col,
                        mec="white", mew=0.8, elinewidth=1, capsize=0, label=f"{name} stereo", zorder=3)
            ax.scatter(x, [p["mono_err"] for p in ps], s=22, marker="D", facecolors="none", edgecolors=col, linewidths=1,
                       label=f"{name} mono (A only)", zorder=3)
        ax.axhspan(-TARGET_MM, TARGET_MM, color=GRID, alpha=0.6, lw=0, zorder=0)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel(xl, color=INK, fontsize=9)
        ax.set_ylabel("Distance − rough reference (mm)", color=INK, fontsize=9)
    axs[1].set_title("Distance to id 0 vs rough reference (bars: ±reference unc.)", color=INK, fontsize=10, loc="left")
    axs[2].set_title("Same, vs along-view fraction (grey: ±10 mm)", color=INK, fontsize=10, loc="left")
    for ax in axs:
        _style(ax)
    for ax in (axs[0], axs[1]):
        leg = ax.legend(frameon=False, fontsize=7, loc="best")
        for t in leg.get_texts():
            t.set_color(INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_repeat(repeat: dict, path: str):
    """Same layout shot twice: change of every distance between the two shots, per method."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for key, rep in repeat.items():
        pairs = list(rep)
        x = np.arange(len(pairs))
        fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
        for (k, label, col, mk), dx in zip((("stereo", "stereo (calibrated R, T)", C1, "o"),
                                            ("edge_scaled", "stereo, scale from 40 mm marker edges", C2, "s"),
                                            ("mono", "mono (image A only)", INK2, "D")), (-0.18, 0, 0.18)):
            ax.scatter(x + dx, [rep[p][k] for p in pairs], s=30, marker=mk, color=col, edgecolors="white",
                       linewidths=0.8, label=label, zorder=3)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x, [f"{p}" for p in pairs])
        ax.set_xlabel("Marker pair (ids)", color=INK, fontsize=9)
        ax.set_ylabel("Distance change (mm)", color=INK, fontsize=9)
        ax.set_title(f"Same layout shot twice ({key}): change of each centre-to-centre distance", color=INK,
                     fontsize=10, loc="left")
        _style(ax)
        leg = ax.legend(frameon=False, fontsize=7, loc="upper left")
        for t in leg.get_texts():
            t.set_color(INK)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        break  # one figure (first scene pair)


def vis_markers(name: str, paths, mA: dict, mB: dict):
    tiles = []
    for s, path, mk in (("A", paths[0], mA), ("B", paths[1], mB)):
        img = load_color(path)
        for i, c in mk.items():
            cv2.polylines(img, [np.int32(c)], True, (0, 200, 0), 8)
            cv2.circle(img, tuple(np.int32(c[0])), 18, (0, 0, 255), -1)  # first corner (TL)
            cv2.putText(img, f"id {i}", tuple(np.int32(c.mean(0) + [-80, -np.ptp(c[:, 1]) / 2 - 40])),
                        cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 10)
        cv2.putText(img, f"{name}_{s}", (60, 160), cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 255, 0), 12)
        tiles.append(downscale(img, 1400)[0])
    cv2.imwrite(os.path.join(VIS, f"markers_{name}.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])


def vis_marker_reprojection(rig: StereoRig, name: str, paths, s: dict, gain: float = 20.0):
    """Per marker crop: detected corners (green) and reprojection error of the triangulated corner (red, x gain)."""
    X = s["res"].points
    rows = []
    for side, path, obs, proj in (("A", paths[0], s["pA"], rig.project_a(X)), ("B", paths[1], s["pB"], rig.project_b(X))):
        img = load_color(path)
        crops = []
        for k, i in enumerate(s["ids"]):
            o, p = obs[4 * k:4 * k + 4], proj[4 * k:4 * k + 4]
            x0, y0 = np.maximum(o.min(0) - 120, 0).astype(int)
            x1, y1 = np.minimum(o.max(0) + 120, img.shape[1::-1]).astype(int)
            crop = img[y0:y1, x0:x1].copy()
            for oo, pp in zip(o - [x0, y0], p - [x0, y0]):
                cv2.circle(crop, tuple(np.int32(oo)), 10, (0, 200, 0), 3)
                cv2.arrowedLine(crop, tuple(np.int32(oo)), tuple(np.int32(oo + gain * (pp - oo))), (0, 0, 255), 3,
                                tipLength=0.3)
            crop = cv2.resize(crop, (400, int(400 * crop.shape[0] / crop.shape[1])))
            crop = cv2.copyMakeBorder(crop[:400], 0, max(0, 400 - crop.shape[0]), 0, 0, cv2.BORDER_CONSTANT, value=(255,) * 3)
            cv2.putText(crop, f"{side} id {i}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            crops.append(crop)
        rows.append(np.hstack(crops))
    out = np.vstack(rows)
    cv2.putText(out, f"green: detected corner, red: reprojection error x{gain:g}", (10, out.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imwrite(os.path.join(VIS, f"marker_reprojection_{name}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 88])


# ============================================================================================ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default=os.path.join(OUT, "stereo_calib.yaml"))
    ap.add_argument("--gt", default=os.path.join(ROOT, "data", "ground_truth.csv"))
    args = ap.parse_args()
    setup_logging()
    rig = StereoRig.from_yaml(args.calib)
    pairs = find_pairs("scenes", "scene")
    if not pairs:
        log.error("no scene pairs in data/scenes")
        return 1
    size = check_image_sizes([p for ab in pairs.values() for p in ab])
    if rig.image_size is not None and tuple(rig.image_size) != tuple(size):
        log.error("scene size %s differs from calibration size %s", size, rig.image_size)
        return 3
    gt = load_ground_truth(args.gt)
    det = make_marker_detector()
    from calibrate import vis_rectified

    scenes = {}
    for name, (pa, pb) in pairs.items():
        mA, mB = detect_markers(load_gray(pa), det), detect_markers(load_gray(pb), det)
        log.info("%s: ids A %s, B %s", name, sorted(mA), sorted(mB))
        s = evaluate_scene(rig, name, mA, mB, gt)
        scenes[name] = s
        log.info("%s: camera B vs calibration: pitch %+.3f deg, roll %+.3f deg (reproj after correction max %.2f px); "
                 "edge scale factor %.4f", name, s["tilt"]["pitch_deg"], s["tilt"]["roll_deg"],
                 s["tilt"]["reproj_max_after"], s["edge_scale"])
        if s["row_err_mean"] > ROW_ERR_FLAG_PX:
            log.warning("%s: mean rectified row error %.1f px: the cradle/scene is not where the calibration expects",
                        name, s["row_err_mean"])
        for i, m in s["markers"].items():
            log.info("%s id %d: Z %.1f mm, edges %s mm, diag %s mm, planarity %.2f mm, reproj max %.2f px, row %.2f px, "
                     "dz %.2f/%.2f mm, mono-stereo %.1f mm", name, i, m["Z"], np.round(m["edges"], 2),
                     np.round(m["diags"], 2), m["planarity"], m["reproj_max"], m["row_err_mean"], m["dz_05"], m["dz_2"],
                     m["mono_vs_stereo"])
        for p in s["pairs"]:
            log.info("%s %d-%d: stereo %.1f mm, mono %.1f mm, ref %s, err %s", name, p["id_a"], p["id_b"], p["dist"],
                     p["mono"], p["gt"], None if p["err"] is None else round(p["err"], 1))
        vis_markers(name, (pa, pb), mA, mB)
        vis_marker_reprojection(rig, name, (pa, pb), s)
        vis_rectified(rig, pairs, name, size, tag="")

    # repeatability across scenes with the same ids (same layout shot twice)
    names = list(scenes)
    repeat = {}
    for n1, n2 in itertools.combinations(names, 2):
        d1 = {(p["id_a"], p["id_b"]): p for p in scenes[n1]["pairs"]}
        d2 = {(p["id_a"], p["id_b"]): p for p in scenes[n2]["pairs"]}
        common = sorted(set(d1) & set(d2))
        repeat[f"{n1} vs {n2}"] = {f"{a}-{b}": dict(stereo=d2[(a, b)]["dist"] - d1[(a, b)]["dist"],
                                                    edge_scaled=d2[(a, b)]["dist_edge_scaled"] - d1[(a, b)]["dist_edge_scaled"],
                                                    mono=d2[(a, b)]["mono"] - d1[(a, b)]["mono"]) for a, b in common}

    write_results_csv(scenes, rig, os.path.join(OUT, "results.csv"))
    plot_scenes(scenes, os.path.join(VIS, "scene_errors.png"))
    if repeat:
        plot_repeat(repeat, os.path.join(VIS, "scene_repeatability.png"))
    keep = ("ids", "only_one_view", "in_ref", "pairs", "row_err_mean", "row_err_max", "reproj_max", "tilt", "edge_scale",
            "edge_scale_markers")
    summary = dict(calib=os.path.relpath(args.calib, ROOT), midpoint=rig.midpoint, baseline=rig.baseline_mm,
                   focal_px=rig.focal_px, repeat=repeat, scenes={})
    for n, s in scenes.items():
        summary["scenes"][n] = {k: s[k] for k in keep}
        summary["scenes"][n]["markers"] = {i: {k: v for k, v in m.items() if k not in ("R", "t", "mono_R")}
                                           for i, m in s["markers"].items()}
    save_json(summary, "scenes_summary.json")
    log.info("wrote results.csv, scenes_summary.json, vis/markers_*, vis/marker_reprojection_*, vis/scene_errors.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
