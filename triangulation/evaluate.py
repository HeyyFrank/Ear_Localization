"""Step 6: calibration accuracy on boards of known geometry.

    python evaluate.py          (after calibrate.py)

(a) validation pose (never used in calibration), both distortion models trained on all 6 poses;
(b) leave-one-pose-out results are computed in calibrate.py (needed for the model choice) via `lopo()`
    and re-plotted here.
Writes output/eval_summary.json and plots / reprojection visualisations in output/vis/.
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import cv2
import numpy as np

from common import (BOARD, OUT, VIS, board_points, common_ids, downscale, find_pairs, load_color, load_json, log,
                    save_json, setup_logging)
from triangulate import StereoRig, plane_fit, kabsch

SEP_BINS = [0, 50, 100, 150, 200, 250, 300]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C1, C2 = "#257de0", "#f47230"


def evaluate_board_pose(rig: StereoRig, detA, detB, board, keep_raw: bool = False) -> dict:
    """Triangulate all ChArUco corners common to A and B and compare with the known board geometry."""
    ids, ca, cb = common_ids(detA, detB)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = rig.triangulate(ca, cb)
    X = res.points
    G = board_points(board, ids)
    iu, ju = np.triu_indices(len(ids), 1)
    d_tri = np.linalg.norm(X[iu] - X[ju], axis=1)
    d_true = np.linalg.norm(G[iu] - G[ju], axis=1)
    err = d_tri - d_true
    scale = float((d_tri * d_true).sum() / (d_true ** 2).sum())
    bins = {}
    for lo, hi in zip(SEP_BINS[:-1], SEP_BINS[1:]):
        m = (d_true > lo) & (d_true <= hi)
        if m.any():
            bins[f"{lo}-{hi}"] = dict(n=int(m.sum()), rms=float(np.sqrt((err[m] ** 2).mean())),
                                      mean=float(err[m].mean()), max=float(np.abs(err[m]).max()))
    _, _, _, rigid_rms = kabsch(G, X)
    _, _, _, rigid_scaled_rms = kabsch(G, X, scale=True)
    _, _, pres = plane_fit(X)

    # monocular reference: board pose from image A alone
    ok, rv, tv = cv2.solvePnP(G, ca, rig.K1, rig.D1, flags=cv2.SOLVEPNP_IPPE)
    rv, tv = cv2.solvePnPRefineLM(G, ca, rig.K1, rig.D1, rv, tv)
    Xp = (cv2.Rodrigues(rv)[0] @ G.T).T + tv.ravel()
    dz = X[:, 2] - Xp[:, 2]
    rp = res.resid_px
    out = dict(
        n_corners=int(len(ids)), n_dist=int(len(err)),
        dist_rms=float(np.sqrt((err ** 2).mean())), dist_max=float(np.abs(err).max()), dist_mean=float(err.mean()),
        scale=scale, scale_ppm=(scale - 1) * 1e6, rigid_rms=rigid_rms, rigid_scaled_rms=rigid_scaled_rms,
        plane_rms=float(np.sqrt((pres ** 2).mean())), plane_max=float(np.abs(pres).max()),
        depth_mean=float(X[:, 2].mean()), depth_min=float(X[:, 2].min()), depth_max=float(X[:, 2].max()),
        pnp_depth_mean=float(Xp[:, 2].mean()),
        depth_vs_pnp_mean=float(dz.mean()), depth_vs_pnp_rms=float(np.sqrt((dz ** 2).mean())),
        depth_vs_pnp_pct=float(100 * dz.mean() / Xp[:, 2].mean()),
        pos_vs_pnp_rms=float(np.sqrt(((X - Xp) ** 2).sum(1).mean())),
        reproj_mean=float(rp.mean()), reproj_max=float(rp.max()), n_reproj_gt2=int((rp.max(1) > 2).sum()),
        dz_05=float(res.dz(0.5).mean()), dz_2=float(res.dz(2.0).mean()), bins=bins,
    )
    if keep_raw:
        out["_raw"] = dict(sep=d_true, err=err, ids=ids, ca=ca, cb=cb, X=X, res=res)
    return out


def lopo(dets: dict, poses: list[str], model: str, size, board, stereo_skip=()) -> dict:
    """Leave-one-pose-out: recalibrate (intrinsics + stereo) without pose k, evaluate pose k.
    Poses in `stereo_skip` (moved between A and B) stay in the intrinsics training set but are never a test fold."""
    from calibrate import calibrate_all, make_rig
    folds, seps, errs = {}, [], []
    for k in [p for p in poses if p not in stereo_skip]:
        train = [p for p in poses if p != k]
        cal = calibrate_all(dets, train, model, size, board, stereo_skip)
        rig = make_rig(cal, size)
        ev = evaluate_board_pose(rig, dets[k]["A"], dets[k]["B"], board, keep_raw=True)
        raw = ev.pop("_raw")
        seps.append(raw["sep"]); errs.append(raw["err"])
        K = cal["intr"]["K"]
        ev.update(train_rms=cal["intr"]["rms"], stereo_rms=cal["stereo"]["rms"], baseline=cal["stereo"]["baseline"],
                  fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]),
                  D=cal["intr"]["D"].tolist())
        folds[k] = ev
    sep, err = np.concatenate(seps), np.concatenate(errs)
    bins = {}
    for lo, hi in zip(SEP_BINS[:-1], SEP_BINS[1:]):
        m = (sep > lo) & (sep <= hi)
        if m.any():
            bins[f"{lo}-{hi}"] = dict(n=int(m.sum()), rms=float(np.sqrt((err[m] ** 2).mean())),
                                      max=float(np.abs(err[m]).max()))
    fx = np.array([f["fx"] for f in folds.values()])
    bl = np.array([f["baseline"] for f in folds.values()])
    overall = dict(dist_rms=float(np.sqrt((err ** 2).mean())), dist_max=float(np.abs(err).max()),
                   worst_fold_rms=float(max(f["dist_rms"] for f in folds.values())),
                   plane_rms=float(np.sqrt(np.mean([f["plane_rms"] ** 2 for f in folds.values()]))),
                   depth_vs_pnp_rms=float(np.sqrt(np.mean([f["depth_vs_pnp_rms"] ** 2 for f in folds.values()]))),
                   fx_spread=float(fx.max() - fx.min()), baseline_spread=float(bl.max() - bl.min()), bins=bins)
    return dict(folds=folds, overall=overall, _sep=sep, _err=err)


# ============================================================================================ plots / vis
def plot_err_vs_sep(series: list[tuple[str, np.ndarray, np.ndarray, str]], title: str, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    for label, sep, err, color in series:
        ax.scatter(sep, err, s=8, color=color, alpha=0.35, linewidths=0, label=label)
        # binned RMS as a line
        c, r = [], []
        for lo, hi in zip(SEP_BINS[:-1], SEP_BINS[1:]):
            m = (sep > lo) & (sep <= hi)
            if m.sum() > 3:
                c.append((lo + hi) / 2); r.append(np.sqrt((err[m] ** 2).mean()))
        ax.plot(c, r, color=color, lw=2, marker="o", ms=5, markeredgecolor="white", markeredgewidth=1.5)
    ax.axhline(0, color=INK2, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_xlabel("True corner separation (mm)", color=INK, fontsize=9)
    ax.set_ylabel("3D distance error (mm)", color=INK, fontsize=9)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    leg = ax.legend(frameon=False, fontsize=8, loc="upper left", markerscale=2)
    for t in leg.get_texts():
        t.set_color(INK)
    ax.text(0.99, 0.02, "dots: every corner pair · line: RMS per 50 mm bin", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7, color=INK2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def vis_reprojection(rig: StereoRig, raw: dict, paths: tuple[str, str], name: str, gain: float = 40.0):
    """Detected corners (green) vs reprojection of the triangulated 3D point (red), error vectors x gain."""
    tiles = []
    X = raw["X"]
    for s, path, obs, proj in (("A", paths[0], raw["ca"], rig.project_a(X)), ("B", paths[1], raw["cb"], rig.project_b(X))):
        img = load_color(path)
        x0, y0 = np.maximum(obs.min(0) - 250, 0).astype(int)
        x1, y1 = np.minimum(obs.max(0) + 250, img.shape[1::-1]).astype(int)
        crop = img[y0:y1, x0:x1].copy()
        for o, p in zip(obs - [x0, y0], proj - [x0, y0]):
            cv2.circle(crop, tuple(np.int32(o)), 14, (0, 200, 0), 4)
            tip = o + gain * (p - o)
            cv2.arrowedLine(crop, tuple(np.int32(o)), tuple(np.int32(tip)), (0, 0, 255), 4, tipLength=0.25)
        cv2.putText(crop, f"{name}_{s}: green=detected, red arrow=reprojection error x{gain:g}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 4)
        tiles.append(downscale(crop, 1200)[0])
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    cv2.imwrite(os.path.join(VIS, f"reprojection_{name}.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="evaluate a tagged calibration, e.g. _excl-pose01")
    tag = ap.parse_args().tag
    setup_logging()
    from calibrate import detect_folder, MODELS
    from common import make_charuco_detector
    summary = load_json(f"calib_summary{tag}.json")
    chosen = summary["chosen"]
    board = BOARD.make()
    det = make_charuco_detector(board)
    vdets, vpairs = detect_folder("validate", "val", board, det)
    cdets, _ = detect_folder("calib", "pose", board, det)
    cdets = {p: cdets[p] for p in summary["poses"]}
    poses = sorted(cdets)
    size = tuple(summary["image_size"])

    out = dict(chosen=chosen, validation={}, lopo={})
    series_val, series_lopo = [], []
    for model, color in zip(MODELS, (C1, C2)):
        rig = StereoRig.from_yaml(os.path.join(OUT, f"stereo_calib_{model}{tag}.yaml"))
        out["validation"][model] = {}
        for v in sorted(vdets):
            ev = evaluate_board_pose(rig, vdets[v]["A"], vdets[v]["B"], board, keep_raw=True)
            raw = ev.pop("_raw")
            out["validation"][model][v] = ev
            series_val.append((f"{model}" + (" (chosen)" if model == chosen else ""), raw["sep"], raw["err"], color))
            if model == chosen:
                vis_reprojection(rig, raw, vpairs[v], v + tag)
            log.info("[%s] %s: %d corners, dist RMS %.3f mm max %.3f mm, scale %+.0f ppm, plane RMS %.3f mm, "
                     "depth-PnP %+.2f mm, reproj max %.2f px", model, v, ev["n_corners"], ev["dist_rms"], ev["dist_max"],
                     ev["scale_ppm"], ev["plane_rms"], ev["depth_vs_pnp_mean"], ev["reproj_max"])
        lo = lopo(cdets, poses, model, size, board, summary.get("stereo_excluded", []))
        series_lopo.append((model + (" (chosen)" if model == chosen else ""), lo.pop("_sep"), lo.pop("_err"), color))
        out["lopo"][model] = lo
        # reprojection vis for the worst LOPO fold is not needed; the summary tables cover it

    plot_err_vs_sep(series_val, "Validation pose: corner-to-corner distance error vs separation",
                    os.path.join(VIS, f"val_error_vs_separation{tag}.png"))
    plot_err_vs_sep(series_lopo, "Leave-one-pose-out (6 folds pooled): distance error vs separation",
                    os.path.join(VIS, f"lopo_error_vs_separation{tag}.png"))
    save_json(out, f"eval_summary{tag}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
