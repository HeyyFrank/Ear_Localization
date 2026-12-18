# Stereo triangulation from still photos (one iPhone, two cradle positions A/B)

Agents and developers who want to use the code: start with `AGENTS.md`.

Units: millimetres. OpenCV convention `X_B = R·X_A + T`; 3D points are in camera-A coordinates.
Originals in `data/` are never modified; everything is written to `output/`.

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt      # Windows; use .venv/bin/python on Linux/Jetson
```

## Steps

| step | command | what it does |
|---|---|---|
| 1–4 | `python calibrate.py` | loads all images with one EXIF-aware loader and asserts equal sizes; runs calibration-free data checks (board flatness, A/B static); ChArUco detection; intrinsics for both distortion models; stereo extrinsics; holder repeatability; rectification row error; leave-one-pose-out for the model choice; writes `output/stereo_calib.yaml`, `calib_summary.json`, `vis/`. Exits with code 3 and writes `output/STOP.md` if a stop condition is hit. |
| 1–4 (options) | `python calibrate.py --exclude pose01` / `--keep-moved` | `--exclude`: leave poses out completely (outputs get the tag `_excl-pose01`). Pairs flagged as "moved between A and B" are used for intrinsics only, unless `--keep-moved`. |
| 6 | `python evaluate.py [--tag _excl-pose01]` | validation pose vs. known board geometry (distances, plane fit, depth vs. PnP, reprojection), leave-one-pose-out tables and plots. |
| report | `python report.py` | builds `output/report.md` from the JSON summaries plus the hand-written `report_notes.md`. |
| 7 | `python markers.py [--calib output/stereo_calib.yaml] [--gt data/ground_truth.csv]` | detects DICT_4X4_50 markers in each `data/scenes/sceneNN` pair, triangulates the 4 corners, checks them (edges 40 mm, diagonals, planarity, reprojection, rectified row error; warns above 3 px), and estimates camera B's pitch/roll against the calibration. Reports positions in camera A, relative to M and in marker id 0's frame. Computes all centre-to-centre distances vs. `ground_truth.csv` (optional; optional column `uncertainty_mm`) and monocular (image A only) distances. Writes `results.csv`, `scenes_summary.json` and `vis/`. Run `report.py` afterwards. |

## Modules

- `common.py`: loader (`load_gray`, EXIF orientation), board/marker constants, ChArUco detection, stop handling.
- `triangulate.py`: **portable core** (numpy/OpenCV/SciPy only, nothing iPhone-specific), reusable on the Jetson.
  - `StereoRig.from_yaml(path)`
  - `rig.triangulate(pA, pB)`: undistortPoints → `cv2.triangulatePoints` → SciPy `least_squares` refinement of the
    reprojection error in both images with the full distortion model. Returns `points` (camera A), `resid_a/resid_b`
    (px) and `dz(dd)` = Z²·dd/(f·B). Warns if a residual is > 2 px.
  - `rig.midpoint` (M = (C_A + C_B)/2, C_B = −Rᵀ·T), `rig.relative_to_midpoint(X)`
  - `kabsch`, `plane_fit` helpers.
- `calibrate.py`, `evaluate.py`, `markers.py`, `report.py`: see the table above. Hand-written conclusions: `report_notes.md` (calibration), `report_notes_scenes.md` (scenes).

## Board / data conventions

- ChArUco `CharucoBoard((9,7), 20.0, 15.0, DICT_5X5_100)` (charuco_board_small_9x7_20mm). If the printed square is not exactly 20.0 mm, set the
  measured value in `common.BoardSpec.square_mm`: it sets the scale of every result.
- `data/calib/poseNN_{A,B}.jpg`, `data/validate/valNN_{A,B}.jpg`, `data/scenes/sceneNN_{A,B}.jpg`, `data/ground_truth.csv`.
