"""Shared helpers: image loading, board definition, ChArUco detection, small I/O utilities.

Everything is in millimetres. Nothing in here is specific to the iPhone except `load_gray`,
which applies EXIF orientation (a no-op for frames grabbed from a machine-vision camera).
"""
from __future__ import annotations

import glob
import json
import logging
import os
import re
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "output")
VIS = os.path.join(OUT, "vis")

log = logging.getLogger("stereo")


def setup_logging() -> None:
    os.makedirs(VIS, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(OUT, "run.log"), mode="a")],
    )


# --------------------------------------------------------------------------------------------
# Board / marker definitions
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class BoardSpec:
    # charuco_board_small_9x7_20mm (since 2026-12-17; the 11x7 / 25 mm paper board is retired)
    squares_x: int = 9
    squares_y: int = 7
    square_mm: float = 20.0
    marker_mm: float = 15.0
    dictionary: int = cv2.aruco.DICT_5X5_100
    dictionary_name: str = "DICT_5X5_100"

    def make(self) -> cv2.aruco.CharucoBoard:
        d = cv2.aruco.getPredefinedDictionary(self.dictionary)
        return cv2.aruco.CharucoBoard((self.squares_x, self.squares_y), self.square_mm, self.marker_mm, d)


BOARD = BoardSpec()

MARKER_DICT = cv2.aruco.DICT_4X4_50
MARKER_DICT_NAME = "DICT_4X4_50"
MARKER_EDGE_MM = 40.0
REFERENCE_MARKER_ID = 0
NOMINAL_BASELINE_MM = 80.0


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------
def load_gray(path: str) -> np.ndarray:
    """The ONE image loader: apply EXIF orientation, return 8-bit grayscale (H, W)."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return np.asarray(im.convert("L")).copy()


def load_color(path: str) -> np.ndarray:
    """Same orientation handling as load_gray, BGR output (for visualisations only)."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)


def oriented_size(path: str) -> tuple[int, int]:
    """(width, height) after EXIF orientation, without decoding pixels."""
    with Image.open(path) as im:
        w, h = im.size
        orient = im.getexif().get(274, 1)
    return (h, w) if orient in (5, 6, 7, 8) else (w, h)


def find_pairs(folder: str, prefix: str) -> dict[str, tuple[str, str]]:
    """Return {name: (path_A, path_B)} for files like <prefix>NN_A.jpg / _B.jpg (case-insensitive ext)."""
    pairs: dict[str, dict[str, str]] = {}
    for p in glob.glob(os.path.join(DATA, folder, "*")):
        m = re.match(rf"({prefix}\d+)_([AB])\.(jpe?g|png)$", os.path.basename(p), re.IGNORECASE)
        if m:
            pairs.setdefault(m.group(1), {})[m.group(2).upper()] = p
    out = {}
    for name in sorted(pairs):
        if set(pairs[name]) != {"A", "B"}:
            raise RuntimeError(f"{folder}/{name}: missing A or B image")
        out[name] = (pairs[name]["A"], pairs[name]["B"])
    return out


def check_image_sizes(paths: list[str]) -> tuple[int, int]:
    sizes = {p: oriented_size(p) for p in paths}
    uniq = set(sizes.values())
    if len(uniq) != 1:
        detail = "\n".join(f"  {os.path.relpath(p, ROOT)}: {s}" for p, s in sizes.items())
        raise StopCondition(
            "Image sizes differ",
            f"Found sizes {sorted(uniq)}:\n{detail}\n"
            "Likely cause: a different camera mode/lens (e.g. 0.5x or 2x, or 48 MP vs 12/24 MP), a crop/edit, "
            "or an inconsistent EXIF rotation. Reshoot the affected images with the same camera mode.",
        )
    size = uniq.pop()
    log.info("All %d images have size %dx%d (W x H, after EXIF orientation)", len(paths), *size)
    return size


class StopCondition(RuntimeError):
    def __init__(self, title: str, detail: str):
        super().__init__(f"{title}: {detail}")
        self.title, self.detail = title, detail


def write_stop(errs, path: str | None = None) -> None:
    errs = errs if isinstance(errs, (list, tuple)) else [errs]
    path = path or os.path.join(OUT, "STOP.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("# STOPPED\n\n")
        for e in errs:
            f.write(f"## {e.title}\n\n{e.detail}\n\n")
            log.error("STOP: %s: %s", e.title, e.detail)
    log.error("(see %s)", path)


# --------------------------------------------------------------------------------------------
# ChArUco detection
# --------------------------------------------------------------------------------------------
@dataclass
class CharucoDet:
    ids: np.ndarray          # (N,) int
    corners: np.ndarray      # (N, 2) float64 pixels
    marker_ids: np.ndarray   # (M,)
    marker_corners: list     # list of (1,4,2)


def make_charuco_detector(board: cv2.aruco.CharucoBoard) -> cv2.aruco.CharucoDetector:
    dp = cv2.aruco.DetectorParameters()
    dp.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    cp = cv2.aruco.CharucoParameters()
    cp.tryRefineMarkers = True
    return cv2.aruco.CharucoDetector(board, cp, dp)


def detect_charuco(gray: np.ndarray, detector: cv2.aruco.CharucoDetector) -> CharucoDet:
    cc, ci, mc, mi = detector.detectBoard(gray)
    if ci is None or len(ci) == 0:
        return CharucoDet(np.zeros(0, int), np.zeros((0, 2)), np.zeros(0, int), [])
    ci = ci.reshape(-1).astype(int)
    cc = cc.reshape(-1, 2).astype(np.float64)
    order = np.argsort(ci)
    return CharucoDet(ci[order], cc[order], mi.reshape(-1) if mi is not None else np.zeros(0, int), list(mc or []))


def common_ids(a: CharucoDet, b: CharucoDet):
    ids = np.intersect1d(a.ids, b.ids)
    ia = np.searchsorted(a.ids, ids)
    ib = np.searchsorted(b.ids, ids)
    return ids, a.corners[ia], b.corners[ib]


def board_points(board: cv2.aruco.CharucoBoard, ids: np.ndarray) -> np.ndarray:
    return np.asarray(board.getChessboardCorners(), np.float64).reshape(-1, 3)[ids]


# --------------------------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------------------------
def rot_angle_axis(R: np.ndarray) -> tuple[float, np.ndarray]:
    rv, _ = cv2.Rodrigues(np.asarray(R, np.float64))
    ang = float(np.linalg.norm(rv))
    axis = (rv.ravel() / ang) if ang > 0 else np.array([0.0, 0.0, 1.0])
    return float(np.degrees(ang)), axis


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def save_json(obj, name: str) -> str:
    path = os.path.join(OUT, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, indent=1)
    return path


def load_json(name: str):
    with open(os.path.join(OUT, name), encoding="utf-8") as f:
        return json.load(f)


def downscale(img: np.ndarray, max_side: int = 1600) -> tuple[np.ndarray, float]:
    s = max_side / max(img.shape[:2])
    if s >= 1:
        return img, 1.0
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s
