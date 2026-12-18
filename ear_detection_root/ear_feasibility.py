"""
Ear-detection feasibility test: YOLO pose (COCO ear keypoints) vs. Ear-segmentation-ai U-Net.

Usage (from the project root, with the venv):
    .venv\\Scripts\\python.exe ear_feasibility.py
    .venv\\Scripts\\python.exe ear_feasibility.py --data data --out output\\photos_cpu --device cpu

For every image in --data the script tests two variants:
    colour : the original photo
    gray   : grayscale converted back to 3 channels (mimics an IR camera)

Outputs (all inside --out, originals are never touched):
    gray_inputs/<name>_gray.png     grayscale copies that were fed to the models
    vis/<name>_<variant>.jpg        side-by-side: YOLO ear points | segmentation mask + centroid
    results.csv / results.json      one row per image x variant
    model_stats.json                parameter counts, memory use
    auto_summary.md                 auto-generated tables (re-created on every run)

Optional: a CSV with columns "image,category" (e.g. side / behind / hair) passed via
--categories, used to group detection rates per view type.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
LEFT_EAR, RIGHT_EAR = 3, 4  # COCO keypoint indices (person's left / right ear)
ROOT = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- utils
def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 2**20


def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def reset_gpu_peak(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def gpu_peak_mb(device: str) -> float | None:
    if device.startswith("cuda"):
        return torch.cuda.max_memory_allocated() / 2**20
    return None


def timed(fn, img, device: str, repeat: int):
    """One untimed call (warm-up for this image shape), then the median of `repeat` timed calls.
    Time covers preprocessing + inference + postprocessing."""
    res = fn(img)
    ts = []
    for _ in range(repeat):
        sync(device)
        t0 = time.perf_counter()
        res = fn(img)
        sync(device)
        ts.append((time.perf_counter() - t0) * 1000)
    return res, round(float(np.median(ts)), 1)


def to_gray3(img_bgr: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def load_categories(path: Path | None) -> dict[str, str]:
    if not path or not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["image"].strip(): r["category"].strip() for r in csv.DictReader(f)}


# --------------------------------------------------------------------------- YOLO pose
class YoloEars:
    def __init__(self, weights: Path, device: str, imgsz: int = 640, pad: float = 1.0):
        """pad > 1 places the image in the centre of a grey canvas pad x larger ("zoom out").
        Together with a smaller imgsz this makes close-ups (head filling the frame) look like the
        wider COCO scenes the model was trained on. Coordinates are mapped back to the input image."""
        from ultralytics import YOLO

        self.device, self.imgsz, self.pad = device, imgsz, pad
        self.model = YOLO(str(weights))
        self.name = weights.name
        self.n_params = sum(p.numel() for p in self.model.model.parameters())

    def __call__(self, img_bgr: np.ndarray) -> dict:
        ox = oy = 0
        if self.pad > 1:
            H, W = img_bgr.shape[:2]
            PH, PW = int(H * self.pad), int(W * self.pad)
            oy, ox = (PH - H) // 2, (PW - W) // 2
            canvas = np.full((PH, PW, 3), 114, np.uint8)
            canvas[oy:oy + H, ox:ox + W] = img_bgr
            img_bgr = canvas
        res = self.model.predict(img_bgr, imgsz=self.imgsz, device=self.device, verbose=False)[0]

        out = {"yolo_person": False, "yolo_n_persons": 0, "yolo_person_conf": None, "yolo_box": None}
        for side in ("left", "right"):
            out.update({f"yolo_{side}_x": None, f"yolo_{side}_y": None, f"yolo_{side}_conf": None})

        if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
            return out
        best = int(res.boxes.conf.argmax())  # most confident person
        kxy = res.keypoints.xy[best].cpu().numpy() - np.array([ox, oy], np.float32)
        kconf = res.keypoints.conf[best].cpu().numpy() if res.keypoints.conf is not None else np.ones(len(kxy))
        out.update({
            "yolo_person": True,
            "yolo_n_persons": len(res.boxes),
            "yolo_person_conf": round(float(res.boxes.conf[best]), 3),
            "yolo_box": [round(float(v) - (ox, oy)[i % 2], 1) for i, v in enumerate(res.boxes.xyxy[best].tolist())],
        })
        for side, k in (("left", LEFT_EAR), ("right", RIGHT_EAR)):
            out[f"yolo_{side}_x"] = round(float(kxy[k, 0]), 1)
            out[f"yolo_{side}_y"] = round(float(kxy[k, 1]), 1)
            out[f"yolo_{side}_conf"] = round(float(kconf[k]), 3)
        return out


# --------------------------------------------------------------------------- Ear segmentation
class EarSeg:
    """Ear-segmentation-ai U-Net (resnet18 encoder), loaded directly from the release .pth.

    The pip package's own EarModel wrapper calls torch.load() without weights_only=False,
    which fails on torch >= 2.6, and resizes to a fixed 480x320 ignoring aspect ratio.
    Here: keep aspect ratio, resize the long side to `size`, pad to a multiple of 32,
    threshold the sigmoid output at 0.5 (same as the package's .round()).
    """

    def __init__(self, weights: Path, device: str, size: int = 640):
        from segmentation_models_pytorch.encoders import get_preprocessing_fn

        self.device, self.size = device, size
        self.model = torch.load(str(weights), map_location=device, weights_only=False).eval().to(device)
        self.prep = get_preprocessing_fn("resnet18", "imagenet")
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self.name = weights.name

    @torch.no_grad()
    def __call__(self, img_bgr: np.ndarray) -> tuple[dict, np.ndarray]:
        H, W = img_bgr.shape[:2]
        s = self.size / max(H, W)
        h, w = int(round(H * s)), int(round(W * s))
        ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
        rgb = cv2.cvtColor(cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        rgb = cv2.copyMakeBorder(rgb, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
        x = self.prep(rgb).transpose(2, 0, 1).astype("float32")
        x = torch.from_numpy(x).unsqueeze(0).to(self.device)
        prob = self.model(x)[0, 0, :h, :w].float().cpu().numpy()

        prob_full = cv2.resize(prob, (W, H), interpolation=cv2.INTER_LINEAR)
        mask = (prob_full > 0.5).astype(np.uint8)
        area = int(mask.sum())
        out = {"seg_found": area > 0, "seg_area_px": area, "seg_n_blobs": 0,
               "seg_cx": None, "seg_cy": None, "seg_largest_area_px": 0,
               "seg_max_prob": round(float(prob.max()), 3)}
        if area > 0:
            ys, xs = np.nonzero(mask)
            out["seg_cx"], out["seg_cy"] = round(float(xs.mean()), 1), round(float(ys.mean()), 1)
            n, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
            out["seg_n_blobs"] = n - 1
            big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            out["seg_largest_area_px"] = int(stats[big, cv2.CC_STAT_AREA])
            out["seg_largest_cx"] = round(float(cents[big, 0]), 1)
            out["seg_largest_cy"] = round(float(cents[big, 1]), 1)
        return out, mask


# --------------------------------------------------------------------------- agreement
def agreement(r: dict, kp_thr: float) -> dict:
    """Pixel distance between the segmentation centroid (largest blob) and the nearest
    confident YOLO ear keypoint. Also normalised by sqrt(largest mask area) ~ ear size."""
    out = {"agree_ear": None, "agree_dist_px": None, "agree_dist_rel": None}
    if not r["seg_found"]:
        return out
    cx, cy = r.get("seg_largest_cx"), r.get("seg_largest_cy")
    best = None
    for side in ("left", "right"):
        c = r.get(f"yolo_{side}_conf")
        if c is not None and c >= kp_thr:
            d = float(np.hypot(r[f"yolo_{side}_x"] - cx, r[f"yolo_{side}_y"] - cy))
            if best is None or d < best[1]:
                best = (side, d)
    if best:
        out["agree_ear"] = best[0]
        out["agree_dist_px"] = round(best[1], 1)
        out["agree_dist_rel"] = round(best[1] / max(np.sqrt(r["seg_largest_area_px"]), 1), 2)
    return out


# --------------------------------------------------------------------------- visualisation
def draw(img_bgr: np.ndarray, r: dict, mask: np.ndarray, kp_thr: float, title: str) -> np.ndarray:
    H, W = img_bgr.shape[:2]
    sc = max(H, W) / 1000.0
    rad, th, fs = max(int(12 * sc), 4), max(int(3 * sc), 1), 0.9 * sc

    left = img_bgr.copy()
    if r["yolo_person"]:
        x1, y1, x2, y2 = map(int, r["yolo_box"])
        cv2.rectangle(left, (x1, y1), (x2, y2), (255, 200, 0), th)
        for side, col in (("left", (0, 255, 0)), ("right", (0, 0, 255))):
            c = r[f"yolo_{side}_conf"]
            p = (int(r[f"yolo_{side}_x"]), int(r[f"yolo_{side}_y"]))
            if p == (0, 0):  # ultralytics zeroes keypoints it considers invisible
                continue
            cv2.circle(left, p, rad, col, th if c >= kp_thr else max(th // 2, 1))
            cv2.putText(left, f"{side[0].upper()} {c:.2f}", (p[0] + rad + 4, p[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, fs, col, th)
    else:
        cv2.putText(left, "no person", (20, int(60 * sc)), cv2.FONT_HERSHEY_SIMPLEX, 1.5 * fs, (0, 0, 255), th)

    right = img_bgr.copy()
    if mask.any():
        overlay = right.copy()
        overlay[mask > 0] = (255, 0, 255)
        right = cv2.addWeighted(overlay, 0.45, right, 0.55, 0)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(right, cnts, -1, (255, 0, 255), th)
        c = (int(r["seg_largest_cx"]), int(r["seg_largest_cy"]))
        cv2.drawMarker(right, c, (0, 255, 255), cv2.MARKER_CROSS, 3 * rad, th)
        cv2.putText(right, f"area {r['seg_area_px']}", (c[0] + rad + 4, c[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 255), th)
    else:
        cv2.putText(right, f"no ear (max p={r['seg_max_prob']:.2f})", (20, int(60 * sc)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5 * fs, (0, 0, 255), th)

    for im, lab in ((left, "YOLO pose ears"), (right, "Ear segmentation")):
        cv2.putText(im, f"{title} | {lab}", (20, H - int(30 * sc)), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2 * fs, (255, 255, 255), th + 2)
    combo = np.hstack([left, np.full((H, max(int(10 * sc), 2), 3), 255, np.uint8), right])
    s = 1600 / combo.shape[0] if combo.shape[0] > 1600 else 1.0
    return cv2.resize(combo, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else combo


# --------------------------------------------------------------------------- report
def fmt(v, nd=0):
    return "–" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def write_auto_summary(rows: list[dict], stats: dict, path: Path, kp_thr: float) -> None:
    L = ["# Auto-generated summary", "",
         f"Device: {stats['device']} | YOLO model: {stats['yolo']['name']} | ear keypoint threshold: {kp_thr}", "",
         "## Per image", "",
         "| image | variant | category | YOLO person | left ear (x, y) conf | right ear (x, y) conf | seg found | seg area px | seg centroid (x, y) | blobs | dist YOLO–seg px (rel) | YOLO ms | seg ms |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ears = []
        for s in ("left", "right"):
            ears.append("–" if r[f"yolo_{s}_conf"] is None else
                        f"({r[f'yolo_{s}_x']:.0f}, {r[f'yolo_{s}_y']:.0f}) {r[f'yolo_{s}_conf']:.2f}")
        cen = "–" if r["seg_cx"] is None else f"({r['seg_largest_cx']:.0f}, {r['seg_largest_cy']:.0f})"
        dist = "–" if r["agree_dist_px"] is None else f"{r['agree_dist_px']:.0f} ({r['agree_dist_rel']:.2f})"
        L.append(f"| {r['image']} | {r['variant']} | {r['category']} | {'yes' if r['yolo_person'] else 'no'} | "
                 f"{ears[0]} | {ears[1]} | {'yes' if r['seg_found'] else 'no'} | {r['seg_area_px']} | {cen} | "
                 f"{r['seg_n_blobs']} | {dist} | {r['yolo_time_ms']} | {r['seg_time_ms']} |")

    L += ["", "## Detection rate by category and variant", "",
          "| category | variant | n | YOLO ear (conf ≥ thr) | segmentation ear |", "|---|---|---|---|---|"]
    groups: dict[tuple, list] = {}
    for r in rows:
        groups.setdefault((r["category"], r["variant"]), []).append(r)
    for (cat, var), g in sorted(groups.items()):
        ny = sum(r["yolo_ear_found"] for r in g)
        ns = sum(r["seg_found"] for r in g)
        L.append(f"| {cat} | {var} | {len(g)} | {ny}/{len(g)} | {ns}/{len(g)} |")

    L += ["", "## Models", "", "| model | params | GPU peak alloc MB | process RAM increase on load MB | mean time ms |",
          "|---|---|---|---|---|"]
    for k in ("yolo", "seg"):
        m = stats[k]
        L.append(f"| {m['name']} | {m['params']:,} | {fmt(m['gpu_peak_mb'], 0)} | {m['ram_load_mb']:.0f} | {fmt(m['mean_ms'], 1)} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "output" / "photos"))
    ap.add_argument("--yolo", default=str(ROOT / "models" / "yolo26n-pose.pt"))
    ap.add_argument("--seg", default=str(ROOT / "models" / "earsegmentation_model_v1_46.pth"))
    ap.add_argument("--categories", default=str(ROOT / "image_categories.csv"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--yolo-imgsz", type=int, default=640,
                    help="YOLO input size. 320 is much more robust for close-ups (see results.md section C)")
    ap.add_argument("--yolo-pad", type=float, default=1.0,
                    help="zoom out by padding the image to pad x its size before YOLO (e.g. 1.5)")
    ap.add_argument("--seg-size", type=int, default=320,
                    help="long side fed to the U-Net. 320 (close to the package's 480x320) was more robust "
                         "than 640 when the ear is large in the frame")
    ap.add_argument("--max-mp", type=float, default=0,
                    help="downscale every input to at most this many megapixels first (e.g. 1.0 to mimic a "
                         "1 MP camera). 0 = native resolution. Reported coordinates are in the downscaled image")
    ap.add_argument("--repeat", type=int, default=3, help="timed runs per model per image (median reported)")
    ap.add_argument("--kp-thr", type=float, default=0.5, help="ear keypoint confidence counted as 'found'")
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    (out / "gray_inputs").mkdir(parents=True, exist_ok=True)
    (out / "vis").mkdir(parents=True, exist_ok=True)
    cats = load_categories(Path(args.categories))
    images = sorted(p for p in data.iterdir() if p.suffix.lower() in IMG_EXTS)
    print(f"{len(images)} images, device={args.device}")
    dev = args.device

    # ---- load models, measuring RAM / GPU memory
    stats = {"device": dev + (f" ({torch.cuda.get_device_name(0)})" if dev.startswith("cuda") else ""),
             "torch": torch.__version__}
    ram0 = rss_mb()
    yolo = YoloEars(Path(args.yolo), dev, args.yolo_imgsz, args.yolo_pad)
    ram1 = rss_mb()
    seg = EarSeg(Path(args.seg), dev, args.seg_size)
    ram2 = rss_mb()
    stats["yolo"] = {"name": yolo.name, "params": yolo.n_params, "ram_load_mb": ram1 - ram0}
    stats["seg"] = {"name": seg.name, "params": seg.n_params, "ram_load_mb": ram2 - ram1}

    # warm-up so the first timed image is not dominated by CUDA init / cudnn autotune
    dummy = np.zeros((480, 640, 3), np.uint8)
    yolo(dummy)
    seg(dummy)

    rows, peaks = [], {"yolo": 0.0, "seg": 0.0}
    for p in images:
        try:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)  # applies EXIF orientation
            if img is None:
                raise IOError("cv2 could not read the file")
            H0, W0 = img.shape[:2]
            if args.max_mp > 0 and H0 * W0 > args.max_mp * 1e6:
                s = (args.max_mp * 1e6 / (H0 * W0)) ** 0.5
                img = cv2.resize(img, (int(W0 * s), int(H0 * s)), interpolation=cv2.INTER_AREA)
        except Exception as e:
            print(f"[skip] {p.name}: {e}")
            continue
        gray = to_gray3(img)
        cv2.imwrite(str(out / "gray_inputs" / f"{p.stem}_gray.png"), gray)

        for variant, im in (("colour", img), ("gray", gray)):
            r = {"image": p.name, "variant": variant, "category": cats.get(p.name, "unlabelled"),
                 "width": im.shape[1], "height": im.shape[0], "orig_width": W0, "orig_height": H0}
            try:
                reset_gpu_peak(dev)
                yr, r["yolo_time_ms"] = timed(yolo, im, dev, args.repeat)
                r.update(yr)
                peaks["yolo"] = max(peaks["yolo"], gpu_peak_mb(dev) or 0)
            except Exception as e:
                print(f"[YOLO failed] {p.name}/{variant}: {e}")
                r.update({"yolo_person": False, "yolo_error": str(e), "yolo_time_ms": None, "yolo_box": None,
                          **{f"yolo_{s}_{k}": None for s in ("left", "right") for k in ("x", "y", "conf")}})
            try:
                reset_gpu_peak(dev)
                (sr, mask), r["seg_time_ms"] = timed(seg, im, dev, args.repeat)
                peaks["seg"] = max(peaks["seg"], gpu_peak_mb(dev) or 0)
                r.update(sr)
            except Exception as e:
                print(f"[SEG failed] {p.name}/{variant}: {e}")
                mask = np.zeros(im.shape[:2], np.uint8)
                r.update({"seg_found": False, "seg_area_px": 0, "seg_n_blobs": 0, "seg_cx": None, "seg_cy": None,
                          "seg_max_prob": 0.0, "seg_time_ms": None, "seg_error": str(e)})
            r["yolo_ear_found"] = any((r.get(f"yolo_{s}_conf") or 0) >= args.kp_thr for s in ("left", "right"))
            r.update(agreement(r, args.kp_thr))
            rows.append(r)
            cv2.imwrite(str(out / "vis" / f"{p.stem}_{variant}.jpg"),
                        draw(im, r, mask, args.kp_thr, f"{p.stem} [{variant}]"), [cv2.IMWRITE_JPEG_QUALITY, 90])
            print(f"{p.name:30s} {variant:6s} person={r['yolo_person']} "
                  f"L={r.get('yolo_left_conf')} R={r.get('yolo_right_conf')} "
                  f"seg={r['seg_found']} area={r['seg_area_px']} dist={r['agree_dist_px']}")

    for k in ("yolo", "seg"):
        ts = [r[f"{k}_time_ms"] for r in rows if r.get(f"{k}_time_ms") is not None]
        stats[k]["mean_ms"] = float(np.mean(ts)) if ts else None
        stats[k]["gpu_peak_mb"] = peaks[k] if dev.startswith("cuda") else None
    stats["process_ram_end_mb"] = rss_mb()

    # ---- save
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (out / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (out / "model_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    write_auto_summary(rows, stats, out / "auto_summary.md", args.kp_thr)
    print(json.dumps(stats, indent=2))
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
