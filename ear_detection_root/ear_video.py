"""
Video evaluation of the two ear detectors (grayscale only, mimicking the IR camera).

Usage (from the project root, with the venv):
    .venv\\Scripts\\python.exe ear_video.py data\\wenjie-v1.mp4
    .venv\\Scripts\\python.exe ear_video.py data\\clip.mp4 --out output\\video --max-mp 1.0 --step 2

Every frame is converted to grayscale (3 channels) and run through YOLO pose and the
ear segmentation U-Net (models and pre-processing shared with ear_feasibility.py).

Outputs in <out>/<video name>/:
    annotated.mp4     side-by-side: YOLO ear point | segmentation mask + centroid
    frames.csv        one row per frame (positions, confidences, mask area, flags, timings)
    timeseries.png    confidence / position / agreement / mask area over time
    examples/         a few saved frames: YOLO misses, suspicious masks, largest disagreement
    summary.md        detection rates, dropouts, jitter, agreement, speed
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ear_feasibility import ROOT, EarSeg, YoloEars, draw, sync, to_gray3

BLUE, ORANGE = "#257de0", "#f47230"  # series colours (YOLO, segmentation)
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


def best_ear(r: dict) -> tuple[str | None, float, float | None, float | None]:
    """Ear keypoint with the higher confidence (side labels are unreliable from behind)."""
    cands = [(s, r.get(f"yolo_{s}_conf")) for s in ("left", "right")]
    cands = [(s, c) for s, c in cands if c is not None]
    if not cands:
        return None, 0.0, None, None
    s, c = max(cands, key=lambda t: t[1])
    return s, c, r[f"yolo_{s}_x"], r[f"yolo_{s}_y"]


def rolling_median(a: np.ndarray, w: int) -> np.ndarray:
    """Centered rolling median ignoring NaNs."""
    out = np.full_like(a, np.nan, dtype=float)
    h = w // 2
    for i in range(len(a)):
        seg = a[max(0, i - h): i + h + 1]
        seg = seg[~np.isnan(seg)]
        if len(seg):
            out[i] = np.median(seg)
    return out


def runs(mask: np.ndarray) -> list[int]:
    """Lengths of consecutive True runs."""
    out, n = [], 0
    for m in mask:
        if m:
            n += 1
        elif n:
            out.append(n)
            n = 0
    if n:
        out.append(n)
    return out


def jitter(x: np.ndarray, y: np.ndarray, w: int) -> np.ndarray:
    """Per-frame distance of the point from its own short rolling-median track.
    The handheld camera moves smoothly over a few frames, so this isolates detector noise."""
    return np.hypot(x - rolling_median(x, w), y - rolling_median(y, w))


def nanstats(a: np.ndarray) -> tuple[float, float, float]:
    a = a[~np.isnan(a)]
    if not len(a):
        return (np.nan,) * 3
    return float(np.median(a)), float(np.percentile(a, 95)), float(a.max())


def plot(df: dict, fps: float, kp_thr: float, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = df["frame"] / fps
    fig, axs = plt.subplots(5, 1, figsize=(11, 11), sharex=True, constrained_layout=True)
    style = dict(lw=2)

    def deco(ax, ylabel):
        ax.set_ylabel(ylabel, color=INK2)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#c2c2c2")
        ax.tick_params(colors=INK2)

    ax = axs[0]
    ax.plot(t, df["yolo_conf"], color=BLUE, **style, label="YOLO ear keypoint confidence")
    ax.axhline(kp_thr, color=INK2, lw=1, ls="--")
    ax.text(t[-1], kp_thr, f" threshold {kp_thr}", color=INK2, va="bottom", ha="right", fontsize=9)
    ax.set_ylim(-0.02, 1.05)
    deco(ax, "YOLO conf")

    for ax, k, lab in ((axs[1], "x", "x (px)"), (axs[2], "y", "y (px)")):
        ax.plot(t, df[f"yolo_{k}"], color=BLUE, **style, label="YOLO ear point")
        ax.plot(t, df[f"seg_{k}"], color=ORANGE, **style, label="Segmentation centroid")
        deco(ax, lab)
    axs[2].invert_yaxis()

    ax = axs[3]
    ax.plot(t, df["dist_rel"], color=INK, **style)
    deco(ax, "YOLO–seg distance\n(× ear size)")

    ax = axs[4]
    ax.plot(t, df["seg_area"], color=ORANGE, **style)
    flagged = df["seg_flag"].astype(bool)
    ax.scatter(t[flagged], df["seg_area"][flagged], s=36, facecolor="white", edgecolor=ORANGE,
               lw=2, zorder=3, label="suspicious mask (extra blobs / area jump)")
    deco(ax, "mask area (px)")
    ax.set_xlabel("time (s)", color=INK2)

    # shade frames where YOLO missed, on every panel
    miss = df["yolo_conf"] < kp_thr
    for ax in axs:
        for i in np.flatnonzero(miss):
            ax.axvspan(t[i] - 0.5 / fps, t[i] + 0.5 / fps, color="#efefef", lw=0, zorder=0)

    axs[1].legend(loc="upper left", frameon=False, ncols=2)
    axs[4].legend(loc="upper left", frameon=False)
    fig.suptitle(f"{title}  (grey bands = YOLO ear below threshold)", color=INK, fontsize=12)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", default=str(ROOT / "output" / "video"))
    ap.add_argument("--yolo", default=str(ROOT / "models" / "yolo26n-pose.pt"))
    ap.add_argument("--seg", default=str(ROOT / "models" / "earsegmentation_model_v1_46.pth"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seg-size", type=int, default=320)
    ap.add_argument("--yolo-imgsz", type=int, default=640, help="320 is much more robust for close-ups")
    ap.add_argument("--yolo-pad", type=float, default=1.0, help="zoom out by padding before YOLO (e.g. 1.5)")
    ap.add_argument("--kp-thr", type=float, default=0.5)
    ap.add_argument("--max-mp", type=float, default=1.0, help="downscale frames to at most this many MP (0 = native)")
    ap.add_argument("--step", type=int, default=1, help="process every n-th frame")
    ap.add_argument("--jitter-win", type=int, default=7, help="rolling-median window (frames) for jitter")
    args = ap.parse_args()

    vpath = Path(args.video)
    out = Path(args.out) / vpath.stem
    (out / "examples").mkdir(parents=True, exist_ok=True)
    dev = args.device

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {vpath}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"{vpath.name}: {n_total} frames @ {fps:.1f} fps, device={dev}")

    yolo = YoloEars(Path(args.yolo), dev, args.yolo_imgsz, args.yolo_pad)
    seg = EarSeg(Path(args.seg), dev, args.seg_size)
    dummy = np.zeros((480, 640, 3), np.uint8)
    yolo(dummy)
    seg(dummy)

    writer, rows, idx = None, [], -1
    vis_cache = {}  # frame -> rendered visual, only for frames we may save as examples
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % args.step:
            continue
        H0, W0 = frame.shape[:2]
        if args.max_mp > 0 and H0 * W0 > args.max_mp * 1e6:
            s = (args.max_mp * 1e6 / (H0 * W0)) ** 0.5
            frame = cv2.resize(frame, (int(W0 * s), int(H0 * s)), interpolation=cv2.INTER_AREA)
        g = to_gray3(frame)

        r = {"frame": idx, "image": f"{vpath.stem}#{idx}"}
        sync(dev); t0 = time.perf_counter()
        r.update(yolo(g))
        sync(dev); t1 = time.perf_counter()
        sr, mask = seg(g)
        sync(dev); t2 = time.perf_counter()
        r.update(sr)
        r["yolo_time_ms"], r["seg_time_ms"] = (t1 - t0) * 1000, (t2 - t1) * 1000
        side, conf, x, y = best_ear(r)
        r.update({"yolo_side": side, "yolo_conf": conf, "yolo_x": x, "yolo_y": y})
        rows.append(r)

        vis = draw(g, r, mask, args.kp_thr, f"#{idx}")
        if writer is None:
            writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps / args.step, (vis.shape[1], vis.shape[0]))
        writer.write(vis)
        vis_cache[idx] = cv2.resize(vis, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        if len(rows) % 50 == 0:
            print(f"  {len(rows)} frames")
    cap.release()
    if writer:
        writer.release()
    if not rows:
        raise SystemExit("no frames decoded")

    # ---- per-frame arrays
    N = len(rows)
    f = lambda k: np.array([np.nan if r.get(k) is None else float(r[k]) for r in rows])
    frame_no = np.array([r["frame"] for r in rows], float)
    yconf = f("yolo_conf")
    yok = yconf >= args.kp_thr
    yx, yy = np.where(yok, f("yolo_x"), np.nan), np.where(yok, f("yolo_y"), np.nan)
    sok = np.array([bool(r["seg_found"]) for r in rows])
    sx = np.where(sok, f("seg_largest_cx"), np.nan)
    sy = np.where(sok, f("seg_largest_cy"), np.nan)
    area = np.where(sok, f("seg_largest_area_px"), np.nan)
    blobs = f("seg_n_blobs")
    ear_size = np.sqrt(area)

    # suspicious mask: several blobs, or area jumps > 30 % from its rolling median
    area_med = rolling_median(area, 15)
    area_jump = np.abs(area - area_med) / area_med > 0.30
    seg_flag = sok & ((blobs > 1) | np.nan_to_num(area_jump, nan=False).astype(bool))

    dist = np.hypot(yx - sx, yy - sy)
    dist_rel = dist / ear_size
    jy = jitter(yx, yy, args.jitter_win)
    js = jitter(sx, sy, args.jitter_win)
    med_ear = float(np.nanmedian(ear_size))

    # side-label flips among confident frames
    sides = [r["yolo_side"] for r, ok_ in zip(rows, yok) if ok_]
    flips = sum(a != b for a, b in zip(sides, sides[1:]))

    for i, r in enumerate(rows):
        r.update({"yolo_found": bool(yok[i]), "seg_flag": bool(seg_flag[i]),
                  "dist_px": None if np.isnan(dist[i]) else round(float(dist[i]), 1),
                  "dist_rel": None if np.isnan(dist_rel[i]) else round(float(dist_rel[i]), 3),
                  "yolo_jitter_px": None if np.isnan(jy[i]) else round(float(jy[i]), 1),
                  "seg_jitter_px": None if np.isnan(js[i]) else round(float(js[i]), 1)})

    keys = ["frame", "yolo_person", "yolo_person_conf", "yolo_side", "yolo_conf", "yolo_found", "yolo_x", "yolo_y",
            "seg_found", "seg_n_blobs", "seg_largest_area_px", "seg_largest_cx", "seg_largest_cy", "seg_flag",
            "dist_px", "dist_rel", "yolo_jitter_px", "seg_jitter_px", "yolo_time_ms", "seg_time_ms"]
    with open(out / "frames.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(r[k], 2) if isinstance(r.get(k), float) else r.get(k)) for k in keys})

    plot({"frame": frame_no, "yolo_conf": np.nan_to_num(yconf), "yolo_x": yx, "yolo_y": yy, "seg_x": sx,
          "seg_y": sy, "dist_rel": dist_rel, "seg_area": area, "seg_flag": seg_flag},
         fps, args.kp_thr, out / "timeseries.png", f"{vpath.name} — grayscale")

    # ---- example frames
    ex = {}
    for i in np.flatnonzero(~yok)[:: max(1, int((~yok).sum() // 4) or 1)][:4]:
        ex[f"yolo_miss_{rows[i]['frame']:04d}"] = rows[i]["frame"]
    for i in np.flatnonzero(seg_flag)[:: max(1, int(seg_flag.sum() // 4) or 1)][:4]:
        ex[f"seg_flag_{rows[i]['frame']:04d}"] = rows[i]["frame"]
    if np.any(~np.isnan(dist_rel)):
        i = int(np.nanargmax(dist_rel))
        ex[f"max_disagree_{rows[i]['frame']:04d}"] = rows[i]["frame"]
    for name, fr in ex.items():
        cv2.imwrite(str(out / "examples" / f"{name}.jpg"), vis_cache[fr], [cv2.IMWRITE_JPEG_QUALITY, 88])

    # ---- summary
    yr, sr_ = runs(~yok), runs(~sok)
    both = yok & sok
    yt, st = f("yolo_time_ms"), f("seg_time_ms")
    jy_m, jy_95, _ = nanstats(jy)
    js_m, js_95, _ = nanstats(js)
    d_m, d_95, d_max = nanstats(dist_rel)
    rel = (lambda v: v / med_ear) if med_ear == med_ear else (lambda v: np.nan)
    L = [f"# Video evaluation: {vpath.name} (grayscale)", "",
         f"{N} frames analysed (step {args.step}) of {n_total} @ {fps:.1f} fps, "
         f"frame size {g.shape[1]}×{g.shape[0]}, device {dev}, YOLO {Path(args.yolo).name} imgsz {args.yolo_imgsz} "
         f"pad {args.yolo_pad}, seg input {args.seg_size}, "
         f"keypoint threshold {args.kp_thr}. Median ear size √(mask area) = {med_ear:.0f} px.", "",
         "| metric | YOLO26n-pose ear point | Segmentation centroid |", "|---|---|---|",
         f"| frames with ear found | {yok.sum()}/{N} ({100*yok.mean():.1f} %) | {sok.sum()}/{N} ({100*sok.mean():.1f} %) |",
         f"| longest dropout (frames) | {max(yr) if yr else 0} ({(max(yr) if yr else 0)/fps*args.step:.2f} s) | "
         f"{max(sr_) if sr_ else 0} ({(max(sr_) if sr_ else 0)/fps*args.step:.2f} s) |",
         f"| number of dropouts | {len(yr)} | {len(sr_)} |",
         f"| suspicious masks (extra blobs / area jump > 30 %) | – | {seg_flag.sum()} frames |",
         f"| side-label flips (L↔R) between confident frames | {flips} | – |",
         f"| jitter vs. {args.jitter_win}-frame median track, median / p95 px | {jy_m:.1f} / {jy_95:.1f} | {js_m:.1f} / {js_95:.1f} |",
         f"| same, × ear size | {rel(jy_m):.3f} / {rel(jy_95):.3f} | {rel(js_m):.3f} / {rel(js_95):.3f} |",
         f"| time per frame, median ms (GPU incl. pre/post) | {np.nanmedian(yt):.1f} | {np.nanmedian(st):.1f} |",
         "",
         f"Both found: {both.sum()}/{N} frames. YOLO↔seg distance (× ear size): median {d_m:.2f}, p95 {d_95:.2f}, max {d_max:.2f}.",
         "", "Example frames: " + ", ".join(sorted(ex)) if ex else ""]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
