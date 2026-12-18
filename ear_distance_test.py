"""Ear-to-marker distance from stereo pairs: ear detection (ear_detection_root) + triangulation (triangulation).

    ear_detection_root\\.venv\\Scripts\\python.exe ear_distance_test.py
    ear_detection_root\\.venv\\Scripts\\python.exe ear_distance_test.py --scenes <folder> --out <folder> --ref-mm 400

Input: a folder of photos. Files named <scene>_A.* / <scene>_B.* are paired by name; any other files are paired in the
order they were taken (EXIF time): 1st = A, 2nd = B, and so on. Originals are only read.

Steps per pair (everything runs on grayscale):
  1. Marker   ArUco id 0 (40 mm) in A and B -> its 4 corners, triangulated; "marker" = mean of the corners.
  2. Ear      YOLO pose on the full frame; take the person with the most confident LEFT ear (this also skips the face
              printed on the box, whose visible ear is a right ear). Then YOLO on 15 crops around that ear -> median.
  3. Rig      the A-to-B pose is re-estimated per pair from the static background and the known marker size, because
              the phone does not sit exactly as it did during calibration. The uncorrected result is always reported too.
  4. Match    the ear point of A is found in B by image matching along the epipolar line, so both pixels are the same
              spot on the skin. Features on the head show how far it moved vertically between the two shots.
  5. Distance |ear - marker| in mm.
Output: report.md, results.csv, results.json, vis/.

--fast runs only what the car needs per frame (YOLO on A and B, epipolar match, triangulation) and times it;
--fast-mp 1 imitates a 1 MP camera, --weights <.engine> --direct calls TensorRT directly, --fast-crops 1 adds one zoomed YOLO pass, --fast-refine 1 adds one refinement
step after the closed-form triangulation. Writes fast_<setting>.md.

--check-rig tests step 3 on the marker scenes of the triangulation project instead: the rig is corrected with marker 0
only, then the other markers (never used in the fit) are measured.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "triangulation"))
from common import MARKER_EDGE_MM, REFERENCE_MARKER_ID, load_gray, to_jsonable  # noqa: E402
from markers import MARKER_OBJ, detect_markers, make_marker_detector, mono_pose  # noqa: E402
from triangulate import StereoRig, undistort_points  # noqa: E402

LEFT_EAR, RIGHT_EAR = 3, 4          # COCO keypoints: the person's own left / right
CONF_MIN = 0.5
CROP_SIDES = (1400, 1800, 2200)     # px at 24 MP
CROP_SHIFTS = ((0, 0), (.08, 0), (-.08, 0), (0, .08), (0, -.08))
MATCH_HALF = 110                    # half size of the matching patch, px
METHODS = ("yolo_single", "yolo_crops", "matched")


# ============================================================================================ input
def exif_time(p: Path) -> str:
    with Image.open(p) as im:
        e = im.getexif().get_ifd(0x8769)
    return f"{e.get(0x9003, '')}.{e.get(0x9291, '')}"


def pair_images(folder: Path) -> list[tuple[str, Path, Path]]:
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    named: dict[str, dict[str, Path]] = {}
    rest = []
    for p in files:
        m = re.fullmatch(r"(.+)_([AB])", p.stem, re.IGNORECASE)
        if m:
            named.setdefault(m.group(1), {})[m.group(2).upper()] = p
        else:
            rest.append(p)
    pairs = [(k, v["A"], v["B"]) for k, v in named.items() if len(v) == 2]
    rest.sort(key=lambda p: (exif_time(p), p.name))
    if len(rest) % 2:
        print(f"WARNING: odd number of photos, {rest[-1].name} is ignored")
    pairs += [(f"{a.stem}-{b.stem}", a, b) for a, b in zip(rest[::2], rest[1::2])]
    return pairs


# ============================================================================================ ear detection
class LeftEarDetector:
    """YOLO pose with the close-up settings found in ear_detection_root (yolo26s, imgsz 320, pad x1.5)."""

    def __init__(self, weights: Path, device: str | None, imgsz=320, pad=1.5):
        from ultralytics import YOLO
        self.model, self.device, self.imgsz, self.pad = YOLO(str(weights)), device, imgsz, pad
        self.name = Path(weights).stem

    def persons_many(self, grays: list[np.ndarray]) -> list[list[dict]]:
        """All people in each image, in one batched GPU call. Each image is shrunk BEFORE padding, so the CPU never
        handles a padded full-resolution image (that cost more than the network itself)."""
        imgs, geo = [], []
        for gray in grays:
            H, W = gray.shape
            s = min(1.0, self.imgsz / (self.pad * max(H, W)))
            small = cv2.resize(gray, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else gray
            h, w = small.shape
            oy, ox = int(h * (self.pad - 1) / 2), int(w * (self.pad - 1) / 2)
            imgs.append(cv2.copyMakeBorder(cv2.cvtColor(small, cv2.COLOR_GRAY2BGR), oy, oy, ox, ox,
                                           cv2.BORDER_CONSTANT, value=(114, 114, 114)))
            geo.append((np.array([W / w, H / h]), np.array([ox, oy])))
        out = []
        for r, (sc, o) in zip(self.model.predict(imgs, imgsz=self.imgsz, device=self.device, verbose=False), geo):
            ps = []
            for b in range(len(r.boxes)):
                k, c = r.keypoints.xy[b].cpu().numpy(), r.keypoints.conf[b].cpu().numpy()
                box = r.boxes.xyxy[b].cpu().numpy()
                ps.append(dict(box=np.r_[((box[:2] - o) + .5) * sc - .5, ((box[2:] - o) + .5) * sc - .5],
                               left=((k[LEFT_EAR] - o) + .5) * sc - .5, conf_left=float(c[LEFT_EAR]),
                               conf_right=float(c[RIGHT_EAR])))
            out.append(ps)
        return out

    def persons(self, gray: np.ndarray) -> list[dict]:
        return self.persons_many([gray])[0]

    @staticmethod
    def pick(ps: list[dict]) -> dict | None:
        """The person with the most confident LEFT ear (skips e.g. a printed face that shows its right ear)."""
        cand = [p for p in ps if p["conf_left"] >= CONF_MIN]
        return max(cand, key=lambda p: p["conf_left"]) if cand else None

    def detect(self, gray: np.ndarray) -> dict | None:
        ps = self.persons(gray)
        best = self.pick(ps)
        if best is None:
            return None
        H, W = gray.shape
        pts = []
        for s in CROP_SIDES:
            s = min(s, H, W)
            for dx, dy in CROP_SHIFTS:
                x0 = int(np.clip(best["left"][0] + (dx - .5) * s, 0, W - s))
                y0 = int(np.clip(best["left"][1] + (dy - .5) * s, 0, H - s))
                q = self.pick(self.persons(gray[y0:y0 + s, x0:x0 + s]))
                if q:
                    pts.append(q["left"] + [x0, y0])
        pts = np.array(pts) if pts else best["left"][None]
        return dict(single=best["left"], crops=np.median(pts, 0), crop_pts=pts, conf=best["conf_left"], box=best["box"],
                    n_persons=len(ps))


def _nms(boxes, scores, iou: float):
    """Non-maximum suppression: torchvision's if installed, else a plain version (same result, fine for the few
    dozen candidates left after the confidence threshold). On a Jetson, torchvision usually has to be compiled."""
    try:
        from torchvision.ops import nms
        return nms(boxes, scores, iou)
    except ImportError:
        import torch
    order = scores.argsort(descending=True)
    b = boxes[order]
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = torch.maximum(b[:, None, :2], b[None, :, :2])
    rb = torch.minimum(b[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(2)
    over = (inter / (area[:, None] + area[None, :] - inter)) > iou
    keep = torch.ones(len(b), dtype=torch.bool, device=b.device)
    for i in range(len(b)):                    # greedy, highest score first
        if keep[i]:
            keep[i + 1:] &= ~over[i, i + 1:]
    return order[keep]


class TrtLeftEarDetector:
    """The same detector, but calling a TensorRT engine directly instead of through Ultralytics.

    Everything per frame stays on the GPU: upload the gray frames, shrink + pad them (same 1.5x zoom-out as above),
    run the engine, keep candidates with person confidence >= 0.25, remove overlapping ones (NMS, IoU 0.7: the
    Ultralytics defaults), and copy one small array back. Needs an engine exported with imgsz=320, batch=2."""

    CONF, IOU = 0.25, 0.7
    pick = staticmethod(LeftEarDetector.pick)

    def __init__(self, engine: Path, pad=1.5):
        import tensorrt as trt
        import torch
        self.torch, self.pad, self.name = torch, pad, Path(engine).stem + "_direct"
        with open(engine, "rb") as f:            # Ultralytics writes a JSON header before the engine bytes
            data = f.read()
        n = int.from_bytes(data[:4], "little")
        if 0 < n <= len(data) - 4:
            try:
                json.loads(data[4:4 + n])
                data = data[4 + n:]
            except ValueError:
                pass
        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(data)
        self.ctx = self.engine.create_execution_context()
        self.buf = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            dtype = {trt.float32: torch.float32, trt.float16: torch.float16}[self.engine.get_tensor_dtype(name)]
            t = torch.empty(tuple(self.engine.get_tensor_shape(name)), dtype=dtype, device="cuda")
            self.ctx.set_tensor_address(name, t.data_ptr())
            self.buf[self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT] = t
        self.inp, self.out = self.buf[True], self.buf[False]
        self.batch, self.size = self.inp.shape[0], self.inp.shape[2]

    def persons_many(self, grays: list[np.ndarray]) -> list[list[dict]]:
        torch = self.torch
        import torch.nn.functional as F
        if len(grays) != self.batch:
            raise ValueError(f"this engine takes exactly {self.batch} images")
        S = self.size
        self.inp.fill_(114 / 255)
        geo = []
        for i, g in enumerate(grays):
            H, W = g.shape
            s = S / (self.pad * max(H, W))
            h, w = round(H * s), round(W * s)
            t = torch.from_numpy(np.ascontiguousarray(g)).cuda()[None, None].float()
            y0, x0 = (S - h) // 2, (S - w) // 2
            self.inp[i, :, y0:y0 + h, x0:x0 + w] = F.interpolate(t, (h, w), mode="area")[0] / 255
            geo.append((W / w, H / h, x0, y0))
        self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        o = self.out.float().transpose(1, 2)                 # (batch, candidates, 4 box + 1 conf + 17 x (x, y, conf))
        rows = []
        for i in range(self.batch):
            p = o[i][o[i, :, 4] >= self.CONF]
            xyxy = torch.cat([p[:, :2] - p[:, 2:4] / 2, p[:, :2] + p[:, 2:4] / 2], 1)
            p = torch.cat([xyxy, p[:, 4:]], 1)[_nms(xyxy, p[:, 4], self.IOU)]
            rows.append(torch.cat([torch.full((len(p), 1), i, device=p.device), p], 1))
        rows = torch.cat(rows).cpu().numpy()                 # the only GPU -> CPU copy
        out = [[] for _ in grays]
        for r in rows:
            i = int(r[0])
            sx, sy, x0, y0 = geo[i]
            back = lambda x, y: np.array([(x - x0 + .5) * sx - .5, (y - y0 + .5) * sy - .5])
            k = r[6:].reshape(17, 3)
            out[i].append(dict(box=np.r_[back(*r[1:3]), back(*r[3:5])], left=back(*k[LEFT_EAR, :2]),
                               conf_left=float(k[LEFT_EAR, 2]), conf_right=float(k[RIGHT_EAR, 2])))
        return out


# ============================================================================================ matching
def head_features(gA, gB, pA, pB, half=550, scale=0.5, n_max=2000):
    """SIFT matches on the head around the ear: they show how the head moved and how the patch deforms A -> B.
    Computed at half resolution with at most 2000 features per image: 0.3 s instead of 7-50 s, same result."""
    sift = cv2.SIFT_create(n_max, contrastThreshold=0.01)
    kp, de = [], []
    for g, p in ((gA, pA), (gB, pB)):
        o = np.maximum(np.round(p).astype(int) - half, 0)
        win = cv2.resize(g[o[1]:o[1] + 2 * half, o[0]:o[0] + 2 * half], None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_AREA)
        k, d = sift.detectAndCompute(win, None)
        kp.append((np.array([q.pt for q in k]) + .5) / scale - .5 + o)
        de.append(d)
    m = [a for a, b in cv2.BFMatcher().knnMatch(de[0], de[1], k=2) if a.distance < .7 * b.distance]
    if len(m) < 20:
        raise RuntimeError(f"only {len(m)} matching features around the ear")
    P, Q = kp[0][[a.queryIdx for a in m]], kp[1][[a.trainIdx for a in m]]
    M, inl = cv2.estimateAffine2D(P, Q, ransacReprojThreshold=25 * scale)
    ok = inl.ravel() > 0
    return P[ok], Q[ok], M


def epiline(rig, n):
    """Epipolar line in B (normalised coordinates) of the normalised point n in A: returns y(x)."""
    t = rig.T
    a, b, c = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ rig.R @ np.array([n[0], n[1], 1.0])
    return lambda x: -(a * x + c) / b


def vertical_offset(rig, P, Q) -> np.ndarray:
    """How far (px) each match lies below its epipolar line in B. Static points: ~0. The head: its vertical movement."""
    nA, nB = undistort_points(P, rig.K1, rig.D1), undistort_points(Q, rig.K2, rig.D2)
    return np.array([(b[1] - epiline(rig, a)(b[0])) * rig.K2[1, 1] for a, b in zip(nA, nB)])


def match_on_line(gA, gB, p, q0, rig, M, v_head, half=MATCH_HALF, search=60, step=0.25):
    """Find point p of A in B. Only points on the epipolar line, shifted by the head movement v_head (px), are allowed:
    a free 2D search slides along smooth edges such as the ear rim. Returns the point and its correlation score."""
    L = np.eye(2) if M is None else M[:, :2]                             # None: plain patch, no deformation
    W = np.c_[L, np.array([half, half]) - L @ p]                         # A patch, deformed the way it appears in B
    tpl = cv2.warpAffine(gA, W, (2 * half + 1, 2 * half + 1), flags=cv2.INTER_CUBIC)
    line = epiline(rig, undistort_points(p, rig.K1, rig.D1)[0])
    dx = np.arange(-search, search + step / 2, step)
    xs = undistort_points(np.c_[q0[0] + dx, np.full(len(dx), q0[1])], rig.K2, rig.D2)[:, 0]
    cand = cv2.projectPoints(np.c_[xs, line(xs) + v_head / rig.K2[1, 1], np.ones(len(xs))], np.zeros(3), np.zeros(3),
                             rig.K2, rig.D2)[0].reshape(-1, 2)
    lo = np.floor(cand.min(0)).astype(int) - half - 2
    hi = np.ceil(cand.max(0)).astype(int) + half + 3
    lo = np.maximum(lo, 0)
    score = cv2.matchTemplate(gB[lo[1]:hi[1], lo[0]:hi[0]], tpl, cv2.TM_CCOEFF_NORMED)
    at = (cand - lo - half).astype(np.float32)
    c = cv2.remap(score, at[:, 0][None], at[:, 1][None], cv2.INTER_CUBIC, borderValue=-1)[0]
    k = int(c.argmax())
    return cand[k], float(c[k])


# ============================================================================================ per-pair rig correction
def moved_rig(rig: StereoRig, x) -> StereoRig:
    """x = (pitch, yaw, roll) of camera B in deg, then its shift (y, z) as a fraction of the baseline.
    The baseline length stays at the calibrated value: images alone cannot tell it from depth."""
    R = cv2.Rodrigues(np.radians(np.asarray(x[:3], float)))[0] @ rig.R
    c = rig.centre_b / np.linalg.norm(rig.centre_b) + [0, x[3], x[4]]
    return StereoRig(rig.K1, rig.D1, rig.K2, rig.D2, R, -R @ (c / np.linalg.norm(c) * rig.baseline_mm), rig.image_size)


def epipolar_px(rig: StereoRig, nA, nB) -> np.ndarray:
    """Signed distance (px) between matches and their epipolar lines; ~ vertical mismatch between A and B."""
    t = rig.T
    E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ rig.R
    a, b = np.c_[nA, np.ones(len(nA))], np.c_[nB, np.ones(len(nB))]
    la, lb = a @ E.T, b @ E
    n = np.sqrt((la[:, :2] ** 2).sum(1) + (lb[:, :2] ** 2).sum(1))
    return -np.sign(t[0]) * (b * la).sum(1) / n * np.sqrt(2) * rig.K1[0, 0]


def background_matches(gA, gB, boxes, rig):
    """SIFT matches outside the person box (the person may move between the shots)."""
    sift = cv2.SIFT_create(12000, contrastThreshold=0.01)
    kp, de = [], []
    for g in (gA, gB):
        k, d = sift.detectAndCompute(cv2.resize(g, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), None)
        kp.append((np.array([q.pt for q in k]) + .5) * 2 - .5)
        de.append(d)
    m = [a for a, b in cv2.BFMatcher().knnMatch(de[0], de[1], k=2) if a.distance < .75 * b.distance]
    P, Q = kp[0][[a.queryIdx for a in m]], kp[1][[a.trainIdx for a in m]]

    def inside(p, b):
        mx, my = .04 * (b[2] - b[0]), .04 * (b[3] - b[1])
        return (p[:, 0] > b[0] - mx) & (p[:, 0] < b[2] + mx) & (p[:, 1] > b[1] - my) & (p[:, 1] < b[3] + my)

    disp = P[:, 0] - Q[:, 0]
    keep = ~inside(P, boxes[0]) & ~inside(Q, boxes[1]) & (disp > -20) & (disp < 1500)
    nA, nB = undistort_points(P, rig.K1, rig.D1), undistort_points(Q, rig.K2, rig.D2)
    keep &= np.abs(epipolar_px(rig, nA, nB)) < 80
    return P[keep], Q[keep], nA[keep], nB[keep]


def fit_rig(rig, nA, nB, mA=None, mB=None, sigma_marker=0.5, edge_mm=MARKER_EDGE_MM, rounds=3):
    """Re-estimate camera B for this pair. With mA, mB the 40 mm marker also takes part and fixes the depth scale."""
    use_m = mA is not None
    x0 = np.zeros(5)
    if use_m:
        R0, t0, _ = mono_pose(mA, rig.K1, rig.D1)
        x0 = np.r_[x0, cv2.Rodrigues(R0)[0].ravel(), t0 / 100]
    obj = MARKER_OBJ * edge_mm / MARKER_EDGE_MM
    inl = np.ones(len(nA), bool)

    def fun(x):
        r = moved_rig(rig, x)
        e = epipolar_px(r, nA[inl], nB[inl])
        e = np.sign(e) * np.sqrt(2 * (np.sqrt(1 + e ** 2) - 1))    # robust: grows linearly for outliers
        if not use_m:
            return e
        X = (cv2.Rodrigues(x[5:8])[0] @ obj.T).T + x[8:11] * 100
        return np.r_[e, ((r.project_a(X) - mA).ravel() / sigma_marker), ((r.project_b(X) - mB).ravel() / sigma_marker)]

    for _ in range(rounds):
        x0 = least_squares(fun, x0, x_scale="jac").x
        inl = np.abs(epipolar_px(moved_rig(rig, x0), nA, nB)) < 4
    return moved_rig(rig, x0), x0[:5], inl


# ============================================================================================ distance
def locate(rig, pA, pB, mA, mB) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ear, M = rig.triangulate(pA, pB), rig.triangulate(mA, mB).points
    X, m = ear.points[0], M.mean(0)
    return dict(ear=X, marker=m, d=float(np.linalg.norm(X - m)), ear_from_mid=float(np.linalg.norm(X - rig.midpoint)),
                resid=float(ear.resid_px.max()), edges=np.linalg.norm(M - np.roll(M, -1, 0), axis=1))


def run_pair(name, pa, pb, rig, det, aruco, marks, rng) -> dict:
    gA, gB = load_gray(str(pa)), load_gray(str(pb))
    if rig.image_size and (gA.shape[::-1] != rig.image_size or gB.shape[::-1] != rig.image_size):
        raise RuntimeError(f"image size {gA.shape[::-1]} differs from the calibration {rig.image_size}")
    mA, mB = (detect_markers(g, aruco).get(REFERENCE_MARKER_ID) for g in (gA, gB))
    if mA is None or mB is None:
        raise RuntimeError(f"marker id {REFERENCE_MARKER_ID} not found in both images")
    if mA[:, 0].mean() < mB[:, 0].mean():
        raise RuntimeError("the marker moves the wrong way from A to B: the photos are probably swapped")
    eA, eB = det.detect(gA), det.detect(gB)
    if eA is None or eB is None:
        raise RuntimeError(f"no confident left ear in {'A' if eA is None else 'B'}")

    P, Q, nA, nB = background_matches(gA, gB, (eA["box"], eB["box"]), rig)
    if len(P) < 60:
        raise RuntimeError(f"only {len(P)} background matches: cannot check the camera pose")
    fixed, x, inl = fit_rig(rig, nA, nB, mA, mB)
    bg_only, x_bg, _ = fit_rig(rig, nA, nB)
    hP, hQ, hM = head_features(gA, gB, eA["crops"], eB["crops"])
    v = vertical_offset(fixed, hP, hQ)
    v_head = float(np.median(v))
    q, score = match_on_line(gA, gB, eA["crops"], eB["crops"], fixed, hM, v_head)
    points = dict(yolo_single=(eA["single"], eB["single"]), yolo_crops=(eA["crops"], eB["crops"]),
                  matched=(eA["crops"], q))
    by_half = {h: match_on_line(gA, gB, eA["crops"], eB["crops"], fixed, hM, v_head, half=h)[0] for h in (50, 80, 110, 160, 220)}
    rigs = dict(calibrated=rig, corrected=fixed)
    dist = {m: {k: locate(r, *points[m], mA, mB) for k, r in rigs.items()} for m in METHODS}
    main = dist["matched"]["corrected"]

    # ---- how sensitive is the distance?
    d_of = lambda r, a, b: locate(r, a, b, mA, mB)["d"]
    pA, pB = points["matched"]
    boot = []
    for _ in range(12):
        i = rng.choice(np.flatnonzero(inl), inl.sum())
        jit = lambda m: m + rng.normal(0, .5, m.shape)
        boot.append(d_of(fit_rig(rig, nA[i], nB[i], jit(mA), jit(mB), rounds=1)[0], pA, pB))
    # a 1 mm sideways head movement between the shots looks like this many px of disparity
    px_per_mm = fixed.K1[0, 0] / main["ear"][2]
    sens = dict(rig_fit=float(np.std(boot)),
                match_1px=abs(d_of(fixed, pA, pB + [1, 0]) - main["d"]),
                head_1mm=abs(d_of(fixed, pA, pB + [px_per_mm, 0]) - main["d"]),
                marker_print_02mm=abs(d_of(fit_rig(rig, nA, nB, mA, mB, edge_mm=MARKER_EDGE_MM + .2)[0], pA, pB) - main["d"]),
                yolo_spread=float(np.std([d_of(fixed, a, a + (q - pA)) for a in eA["crop_pts"]])))

    out = dict(scene=name, a=pa.name, b=pb.name, conf=(eA["conf"], eB["conf"]), persons=(eA["n_persons"], eB["n_persons"]),
               points={k: dict(a=v[0], b=v[1]) for k, v in points.items()}, dist=dist, sens=sens,
               crop_std=(eA["crop_pts"].std(0), eB["crop_pts"].std(0)), n_crops=(len(eA["crop_pts"]), len(eB["crop_pts"])),
               match=dict(score=score, d_by_patch={h: d_of(fixed, pA, b) for h, b in by_half.items()}),
               head=dict(n=len(v), vertical_px=v_head, iqr_px=float(np.subtract(*np.percentile(v, [75, 25]))),
                         vertical_mm=v_head / px_per_mm),
               rig=dict(pitch=x[0], yaw=x[1], roll=x[2], shift_y_mm=x[3] * rig.baseline_mm, shift_z_mm=x[4] * rig.baseline_mm,
                        n_background=int(len(P)), n_inliers=int(inl.sum()),
                        bg_err_calibrated=float(np.median(np.abs(epipolar_px(rig, nA, nB)))),
                        bg_err_corrected=float(np.median(np.abs(epipolar_px(fixed, nA, nB)[inl]))),
                        yaw_background_only=x_bg[1], edge_background_only=float(locate(bg_only, pA, pB, mA, mB)["edges"].mean()),
                        d_background_only=d_of(bg_only, pA, pB)),
               marker_px=dict(a=mA, b=mB))

    # ---- hand-marked tragus, if available: mark in A, then the same spot found in B by matching
    if pa.name in marks and pb.name in marks:
        tA = marks[pa.name]
        tB, ts = match_on_line(gA, gB, tA, marks[pb.name], fixed, hM, v_head, half=50, search=20)
        t = locate(fixed, tA, tB, mA, mB)
        out["tragus"] = dict(a=tA, b=tB, score=ts, b_by_eye=marks[pb.name], d=t["d"], ear=t["ear"],
                             d_by_eye=d_of(fixed, tA, marks[pb.name]), d_calibrated=d_of(rig, tA, tB),
                             offset_from_yolo=float(np.linalg.norm(t["ear"] - main["ear"])))
    return out, (gA, gB)


# ============================================================================================ outputs
def visualise(r, imgs, path: Path):
    main = r["dist"]["matched"]["corrected"]
    tiles, zooms = [], []
    for s, g in zip("ab", imgs):
        c = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        e, m = r["points"]["matched"][s], r["marker_px"][s]
        ei, mi = (tuple(int(round(v)) for v in p) for p in (e, m.mean(0)))
        cv2.line(c, ei, mi, (0, 200, 255), 8)
        cv2.polylines(c, [np.int32(m)], True, (0, 200, 0), 12)
        cv2.circle(c, ei, 45, (0, 0, 255), 12)
        txt = f"{main['d']:.0f} mm"
        pos = ((ei[0] + mi[0]) // 2 - 350, (ei[1] + mi[1]) // 2)
        cv2.putText(c, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, 6, (0, 0, 0), 40)
        cv2.putText(c, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, 6, (0, 200, 255), 14)
        cv2.putText(c, f"{s.upper()}: {r[s]}", (60, 180), cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 0, 255), 14)
        tiles.append(cv2.resize(c, None, fx=.2, fy=.2, interpolation=cv2.INTER_AREA))
        h = 300
        x0, y0 = (int(np.clip(v - h, 0, n - 2 * h)) for v, n in zip(ei, g.shape[::-1]))
        z = cv2.cvtColor(g[y0:y0 + 2 * h, x0:x0 + 2 * h], cv2.COLOR_GRAY2BGR)
        marks = [("yolo_single", r["points"]["yolo_single"][s], (255, 160, 0)),
                 ("yolo_crops", r["points"]["yolo_crops"][s], (0, 200, 255)), ("matched", e, (0, 0, 255))]
        if "tragus" in r:
            marks.append(("tragus (by eye)", r["tragus"][s], (0, 220, 0)))
        for i, (lab, p, col) in enumerate(marks):
            cv2.drawMarker(z, (int(p[0] - x0), int(p[1] - y0)), col, cv2.MARKER_CROSS, 26, 3)
            cv2.putText(z, lab, (12, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 0), 5)
            cv2.putText(z, lab, (12, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, .8, col, 2)
        zooms.append(z)
    H = tiles[0].shape[0]
    z = np.vstack(zooms)
    z = cv2.resize(z, (int(z.shape[1] * H / z.shape[0]), H), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), np.hstack([*tiles, z]), [cv2.IMWRITE_JPEG_QUALITY, 90])


def plot(rs, ref, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    x = np.arange(len(rs))
    for (lab, get, col, mk), dx in zip((("ear, calibrated rig", lambda r: r["dist"]["matched"]["calibrated"]["d"], "#f47230", "s"),
                                        ("ear, rig corrected per pair", lambda r: r["dist"]["matched"]["corrected"]["d"], "#257de0", "o"),
                                        ("tragus marked by eye, corrected rig", lambda r: r.get("tragus", {}).get("d", np.nan), ink2, "D")),
                                       (-.2, 0, .2)):
        v = np.array([get(r) for r in rs])
        ax.scatter(x + dx, v, s=46, color=col, marker=mk, edgecolors="white", linewidths=.8, label=lab, zorder=3)
        for a, b in zip(x + dx, v):
            if np.isfinite(b):
                ax.annotate(f"{b:.0f}", (a, b), (0, 7), textcoords="offset points", ha="center", fontsize=8, color=ink)
    if ref:
        ax.axhline(ref, color=ink2, lw=1, ls="--")
        ax.annotate(f"rough reference {ref:.0f}", (len(rs) - .55, ref), (0, 4), textcoords="offset points", ha="right", fontsize=8, color=ink2)
    ax.set_xticks(x, [r["scene"] for r in rs], fontsize=8)
    ax.set_xlim(-.5, len(rs) - .5)
    ax.margins(y=.25)
    ax.set_ylabel("Ear-to-marker distance (mm)", color=ink, fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, axis="y", color=grid, lw=.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=ink2, labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, 1.14), ncol=3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_report(rs, failed, ref, path: Path):
    f = lambda v: f"{v:.1f}"
    diff = lambda v: f"{v:.1f} ({v - ref:+.1f})" if ref else f(v)
    L = ["# Ear-to-marker distance: automatic results", "",
         f"Distances in mm from the left ear to the centre of marker id {REFERENCE_MARKER_ID}."
         + (f" In brackets: difference from the rough reference of {ref:.0f} mm." if ref else ""), "",
         "## Distance", "",
         "| scene | **matched, corrected rig** | matched, calibrated rig | YOLO crops, corrected | YOLO single, corrected | tragus by eye, corrected |",
         "|---|---|---|---|---|---|"]
    for r in rs:
        d = r["dist"]
        L.append(f"| {r['scene']} | **{diff(d['matched']['corrected']['d'])}** | {diff(d['matched']['calibrated']['d'])} | "
                 f"{f(d['yolo_crops']['corrected']['d'])} | {f(d['yolo_single']['corrected']['d'])} | "
                 f"{f(r['tragus']['d']) if 'tragus' in r else '-'} |")
    L += ["", "## Positions (camera A frame, mm; matched, corrected rig)", "",
          "| scene | ear X, Y, Z | marker X, Y, Z | ear to camera midpoint |", "|---|---|---|---|"]
    for r in rs:
        m = r["dist"]["matched"]["corrected"]
        L.append(f"| {r['scene']} | {', '.join(f'{v:.0f}' for v in m['ear'])} | {', '.join(f'{v:.0f}' for v in m['marker'])} | {m['ear_from_mid']:.0f} |")
    L += ["", "## Detection and matching", "",
          "| scene | left-ear confidence A / B | people found A / B | crop scatter A / B (px, x y) | match score | distance with patch half-size 50 / 80 / 110 / 160 / 220 px | YOLO point to tragus (mm) |",
          "|---|---|---|---|---|---|---|"]
    for r in rs:
        sd = [" ".join(f"{v:.0f}" for v in s) for s in r["crop_std"]]
        L.append(f"| {r['scene']} | {r['conf'][0]:.2f} / {r['conf'][1]:.2f} | {r['persons'][0]} / {r['persons'][1]} | {sd[0]} / {sd[1]} | "
                 f"{r['match']['score']:.3f} | {' / '.join(f'{d:.0f}' for d in r['match']['d_by_patch'].values())} | {f(r['tragus']['offset_from_yolo']) if 'tragus' in r else '-'} |")
    L += ["", "## Camera pose compared with the calibration", "",
          "| scene | pitch / yaw / roll (deg) | shift y / z (mm) | background error before -> after (px) | marker edge before -> after (mm) | background only: yaw, marker edge, distance |",
          "|---|---|---|---|---|---|"]
    for r in rs:
        g, d = r["rig"], r["dist"]["matched"]
        L.append(f"| {r['scene']} | {g['pitch']:.2f} / {g['yaw']:.2f} / {g['roll']:.2f} | {f(g['shift_y_mm'])} / {f(g['shift_z_mm'])} | "
                 f"{f(g['bg_err_calibrated'])} -> {f(g['bg_err_corrected'])} | {d['calibrated']['edges'].mean():.2f} -> {d['corrected']['edges'].mean():.2f} | "
                 f"{g['yaw_background_only']:.2f}, {g['edge_background_only']:.2f}, {f(g['d_background_only'])} |")
    L += ["", "## What changes the distance (mm)", "",
          "| scene | rig fit scatter (1 sd) | 1 px matching error | 1 mm sideways head movement between shots | marker print 0.2 mm off | YOLO crop scatter (1 sd) | measured vertical head movement between shots |",
          "|---|---|---|---|---|---|---|"]
    for r in rs:
        s = r["sens"]
        L.append(f"| {r['scene']} | {f(s['rig_fit'])} | {f(s['match_1px'])} | {f(s['head_1mm'])} | {f(s['marker_print_02mm'])} | {f(s['yolo_spread'])} | "
                 f"{abs(r['head']['vertical_px']):.1f} px = {abs(r['head']['vertical_mm']):.1f} mm ({r['head']['n']} features, IQR {r['head']['iqr_px']:.1f} px) |")
    if failed:
        L += ["", "## Failed", ""] + [f"- {n}: {e}" for n, e in failed]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ============================================================================================ fast (real-time) mode
def scale_rig(rig: StereoRig, s: float) -> StereoRig:
    """The same rig for images resized by s (pixel centres: x_small = (x + 0.5) * s - 0.5)."""
    def K(k):
        k = k.copy()
        k[:2, :2] *= s
        k[:2, 2] = (k[:2, 2] + .5) * s - .5
        return k
    size = None if rig.image_size is None else tuple(round(v * s) for v in rig.image_size)
    return StereoRig(K(rig.K1), rig.D1, K(rig.K2), rig.D2, rig.R, rig.T, size)


def reproject(rig: StereoRig, X, pA, pB, jacobian=False):
    """Reprojection error of 3D point X in A and B: (ax, ay, bx, by) in px, optionally with its 4x3 Jacobian."""
    e, J = [], []
    for R, t, K, D, p in ((np.eye(3), np.zeros(3), rig.K1, rig.D1, pA), (rig.R, rig.T, rig.K2, rig.D2, pB)):
        # projecting the origin with translation R X + t gives d(pixel)/d(translation) = d(pixel)/d(camera point)
        q, j = cv2.projectPoints(np.zeros((1, 3)), np.zeros(3), R @ X + t, K, D)
        e.append(q.ravel() - p)
        J.append(j[:, 3:6] @ R)
    e = np.concatenate(e)
    return (e, np.vstack(J)) if jacobian else e


def triangulate_fast(rig: StereoRig, pA, pB, steps: int = 0):
    """Closed form (undistort, then linear triangulation), plus `steps` Gauss-Newton steps on the reprojection error.
    One step already equals the full iterative refinement. When B's point was found on A's epipolar line (fast mode),
    the two rays meet exactly, the closed form is already optimal and steps change nothing."""
    X = rig.triangulate_linear(pA[None], pB[None])[0]
    for _ in range(steps):
        e, J = reproject(rig, X, pA, pB, jacobian=True)
        X = X - np.linalg.lstsq(J, e, rcond=None)[0]
    return X


class FastPipeline:
    """What has to run for every frame in the car: YOLO on A and B (one batched GPU call), optionally one zoomed crop
    per image (a second batched call), the match of A's ear point along B's epipolar line, triangulation.
    Not included, because a fixed rig with synchronised cameras does not need them per frame: the camera pose fit
    (done once, at calibration) and the head-movement check (no movement between simultaneous shots)."""

    def __init__(self, det: LeftEarDetector, rig: StereoRig, scale: float, crops: int, refine: int = 0):
        self.det, self.rig, self.s, self.crops, self.refine = det, rig, scale, crops, refine
        self.half, self.search = max(int(round(MATCH_HALF * scale)), 12), max(int(round(150 * scale)), 20)
        self.crop_side = int(round(1800 * scale))

    def __call__(self, gA, gB, t: dict | None = None):
        sync = _cuda_sync
        clock = lambda: (sync(), time.perf_counter())[1]
        t0 = clock()
        pa, pb = (self.det.pick(p) for p in self.det.persons_many([gA, gB]))
        t1 = clock()
        if pa is None or pb is None:
            return None
        pA, pB = pa["left"], pb["left"]
        if self.crops:
            boxes = []
            for g, p in ((gA, pA), (gB, pB)):
                H, W = g.shape
                c = min(self.crop_side, H, W)
                boxes.append((int(np.clip(p[0] - c / 2, 0, W - c)), int(np.clip(p[1] - c / 2, 0, H - c)), c))
            res = self.det.persons_many([g[y:y + c, x:x + c] for g, (x, y, c) in zip((gA, gB), boxes)])
            for i, (r, (x, y, c)) in enumerate(zip(res, boxes)):
                q = self.det.pick(r)
                if q is not None:
                    (pA, pB)[i][:] = q["left"] + [x, y]
        t2 = clock()
        q, score = match_on_line(gA, gB, pA, pB, self.rig, None, 0.0, half=self.half, search=self.search)
        t3 = clock()
        X = triangulate_fast(self.rig, pA, q, self.refine)
        t4 = clock()
        if t is not None:
            for k, v in (("YOLO A+B", t1 - t0), ("YOLO crops", t2 - t1), ("epipolar match", t3 - t2),
                         ("triangulate", t4 - t3), ("total", t4 - t0)):
                t.setdefault(k, []).append(v * 1000)
        return dict(ear=X, a=pA, b=q, score=score)      # score (correlation): the quality check of the match


def _cuda_sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def run_fast(scenes: Path, rig, det, aruco, out: Path, mp: float, crops: int, repeat: int, ref: float, refine: int = 0):
    rows, timing_all = [], {}
    full = {}
    if (out / "results.json").exists():
        full = {r["scene"]: r["dist"]["matched"]["corrected"]["d"] for r in json.loads((out / "results.json").read_text())}
    for name, pa, pb in pair_images(scenes):
        t = time.perf_counter()
        gA, gB = load_gray(str(pa)), load_gray(str(pb))
        t_load = (time.perf_counter() - t) * 1000
        # ---- setup, NOT timed: stands in for the one-off calibration of a fixed rig (the phone was re-seated per pair)
        mA, mB = (detect_markers(g, aruco).get(REFERENCE_MARKER_ID) for g in (gA, gB))
        ps = [det.pick(p) for p in det.persons_many([gA, gB])]
        if mA is None or mB is None or None in ps:
            print(f"{name}: FAILED (marker or ear missing)")
            continue
        P, Q, nA, nB = background_matches(gA, gB, (ps[0]["box"], ps[1]["box"]), rig)
        fixed, _, _ = fit_rig(rig, nA, nB, mA, mB)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            marker = fixed.triangulate(mA, mB).points.mean(0)
        s = 1.0 if mp <= 0 else min(1.0, np.sqrt(mp * 1e6 / gA.size))
        if s < 1:   # imitate a lower-resolution camera: the frames arrive at that size, so resizing is not timed
            size = (round(gA.shape[1] * s), round(gA.shape[0] * s))
            gA, gB = (cv2.resize(g, size, interpolation=cv2.INTER_AREA) for g in (gA, gB))
        pipe = FastPipeline(det, scale_rig(fixed, s) if s < 1 else fixed, s, crops, refine)
        # ---- per frame, timed
        for _ in range(3):
            pipe(gA, gB)                                    # warm-up (CUDA kernels, memory)
        timing = {}
        for _ in range(repeat):
            r = pipe(gA, gB, timing)
        if r is None:
            print(f"{name}: FAILED (no confident left ear)")
            continue
        d = float(np.linalg.norm(r["ear"] - marker))
        med = {k: float(np.median(v)) for k, v in timing.items()}
        for k, v in timing.items():
            timing_all.setdefault(k, []).extend(v)
        rows.append(dict(scene=name, d=d, d_full=full.get(name), ear=r["ear"], score=r["score"], ms=med,
                         frame=f"{gA.shape[1]}x{gA.shape[0]}", load_ms=t_load))
        print(f"{name}: {d:.1f} mm, {med['total']:.1f} ms per frame pair ({gA.shape[1]}x{gA.shape[0]})")

    tag = f"{det.name}_{'native' if mp <= 0 else f'{mp:g}mp'}_crops{crops}_refine{refine}"
    import torch
    dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    L = [f"# Fast mode ({tag})", "",
         f"Per-frame steps only, timed {repeat}x after 3 warm-up runs, median. YOLO model: {det.name}, on {dev}; everything else on the CPU.",
         f"Frame size {rows[0]['frame'] if rows else '-'}; YOLO crops per image: {crops}. Triangulation: closed form"
         f"{f' + {refine} Gauss-Newton step(s)' if refine else ''}. "
         "Not timed: JPEG decoding, resizing to the simulated camera size, and the per-pair camera pose fit "
         "(in the car it is done once, at calibration).", "",
         "| scene | distance (mm) | full mode (mm) | difference | match score | YOLO A+B | YOLO crops | match | triangulate | **total (ms)** |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        m = r["ms"]
        df = f"{r['d'] - r['d_full']:+.1f}" if r["d_full"] else "-"
        vs_ref = f" ({r['d'] - ref:+.1f})" if ref else ""
        L.append(f"| {r['scene']} | {r['d']:.1f}{vs_ref} | {r['d_full'] or 0:.1f} | {df} | "
                 f"{r['score']:.3f} | {m['YOLO A+B']:.1f} | {m['YOLO crops']:.1f} | {m['epipolar match']:.1f} | "
                 f"{m['triangulate']:.2f} | **{m['total']:.1f}** |")
    if timing_all:
        L += ["", "All pairs together: " + ", ".join(f"{k} {np.median(v):.1f} ms" for k, v in timing_all.items())
              + f". 95th percentile of total: {np.percentile(timing_all['total'], 95):.1f} ms."]
    (out / f"fast_{tag}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"-> {out / f'fast_{tag}.md'}")


def check_rig(rig, aruco):
    boxes = [np.full(4, -1e9)] * 2          # nobody in these photos
    dist = {}
    for name, pa, pb in pair_images(ROOT / "triangulation/data/scenes"):
        gA, gB = load_gray(str(pa)), load_gray(str(pb))
        mA, mB = detect_markers(gA, aruco), detect_markers(gB, aruco)
        P, Q, nA, nB = background_matches(gA, gB, boxes, rig)
        fixed, x, inl = fit_rig(rig, nA, nB, mA[0], mB[0])
        print(f"{name}: pitch/yaw/roll {x[:3].round(3)} deg, shift {(x[3:] * rig.baseline_mm).round(2)} mm, "
              f"{inl.sum()} of {len(P)} background matches")
        for k, r in (("calibrated", rig), ("corrected", fixed)):
            L = {i: locate(r, mA[i][:1], mB[i][:1], mA[i], mB[i]) for i in sorted(set(mA) & set(mB))}
            dist[name, k] = {i: float(np.linalg.norm(L[i]["marker"] - L[0]["marker"])) for i in L if i}
            print(f"  {k:10s} edge (mm) " + "  ".join(f"id{i} {L[i]['edges'].mean():.2f}" for i in L)
                  + " | distance to id0 " + "  ".join(f"id{i} {d:.1f}" for i, d in dist[name, k].items()))
    names = sorted({n for n, _ in dist})
    if len(names) == 2:
        for k in ("calibrated", "corrected"):
            a, b = (dist[n, k] for n in names)
            print(f"change between the two shots of the same layout, {k}: " + "  ".join(f"id{i} {b[i] - a[i]:+.1f}" for i in a))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", type=Path, default=ROOT / "triangulation/data/ear_scenes")
    ap.add_argument("--calib", type=Path, default=ROOT / "triangulation/output/stereo_calib.yaml")
    ap.add_argument("--weights", type=Path, default=ROOT / "ear_detection_root/models/yolo26s-pose.pt",
                    help="YOLO .pt, or for --fast also a TensorRT .engine built with imgsz=320 batch=2")
    ap.add_argument("--out", type=Path, default=ROOT / "ear_distance_output")
    ap.add_argument("--marks", type=Path, default=ROOT / "ear_distance_marks.csv", help="optional hand-marked points")
    ap.add_argument("--ref-mm", type=float, default=400, help="rough reference distance, only for comparison; 0 = none")
    ap.add_argument("--device", default=None, help="cpu or 0; default: automatic")
    ap.add_argument("--check-rig", action="store_true", help="only test the rig correction on the marker scenes")
    ap.add_argument("--fast", action="store_true", help="real-time mode: time only the per-frame steps, no report checks")
    ap.add_argument("--fast-mp", type=float, default=0, help="fast mode: resize frames to this many megapixels "
                    "to imitate a smaller camera (e.g. 1); 0 = as recorded")
    ap.add_argument("--fast-crops", type=int, choices=(0, 1), default=0, help="fast mode: 1 = one extra zoomed YOLO "
                    "pass per image")
    ap.add_argument("--fast-refine", type=int, default=0, help="fast mode: Gauss-Newton steps after the closed-form "
                    "triangulation (0 = none; 1 already equals the full refinement)")
    ap.add_argument("--direct", action="store_true", help="fast mode with a .engine: call TensorRT directly "
                    "(GPU preprocessing and NMS) instead of through Ultralytics")
    ap.add_argument("--repeat", type=int, default=20, help="fast mode: timed repetitions per pair")
    a = ap.parse_args()
    if a.check_rig:
        return check_rig(StereoRig.from_yaml(str(a.calib)), make_marker_detector())
    if a.weights.suffix == ".engine" and not a.fast:
        ap.error("a TensorRT engine is built for a fixed batch of 2 images: use it with --fast only")
    if a.fast:
        a.out.mkdir(parents=True, exist_ok=True)
        if a.direct and a.weights.suffix != ".engine":
            ap.error("--direct needs a TensorRT .engine as --weights")
        det = TrtLeftEarDetector(a.weights) if a.direct else LeftEarDetector(a.weights, a.device)
        return run_fast(a.scenes, StereoRig.from_yaml(str(a.calib)), det,
                        make_marker_detector(), a.out, a.fast_mp, a.fast_crops, a.repeat, a.ref_mm, a.fast_refine)
    (a.out / "vis").mkdir(parents=True, exist_ok=True)
    marks = {}
    if a.marks.exists():
        with open(a.marks, newline="", encoding="utf-8") as fh:
            marks = {r["image"]: np.array([float(r["x"]), float(r["y"])]) for r in csv.DictReader(fh)}
    rig, det, aruco = StereoRig.from_yaml(str(a.calib)), LeftEarDetector(a.weights, a.device), make_marker_detector()
    rng = np.random.default_rng(0)
    rs, failed = [], []
    for name, pa, pb in pair_images(a.scenes):
        try:
            r, imgs = run_pair(name, pa, pb, rig, det, aruco, marks, rng)
        except RuntimeError as e:
            print(f"{name}: FAILED: {e}")
            failed.append((name, str(e)))
            continue
        rs.append(r)
        visualise(r, imgs, a.out / "vis" / f"{name}.jpg")
        print(f"{name}: {r['dist']['matched']['corrected']['d']:.1f} mm (uncorrected rig {r['dist']['matched']['calibrated']['d']:.1f})")
    if rs:
        plot(rs, a.ref_mm, a.out / "vis" / "distances.png")
    write_report(rs, failed, a.ref_mm, a.out / "report.md")
    (a.out / "results.json").write_text(json.dumps(to_jsonable(rs), indent=1), encoding="utf-8")
    with open(a.out / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["scene", "image_a", "image_b", "point", "rig", "distance_mm", "ear_x", "ear_y", "ear_z", "marker_x", "marker_y", "marker_z", "residual_px"])
        for r in rs:
            for m in METHODS:
                for k, d in r["dist"][m].items():
                    w.writerow([r["scene"], r["a"], r["b"], m, k, *(f"{v:.2f}" for v in (d["d"], *d["ear"], *d["marker"], d["resid"]))])
    print(f"-> {a.out / 'report.md'}")


if __name__ == "__main__":
    main()
