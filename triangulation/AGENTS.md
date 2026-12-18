# Triangulation: guide for agents

This project turns matched pixel points from a stereo pair (image A, image B) into 3D points in millimetres.
The goal is 3D positions and distances with ≤ 10 mm error, first with one iPhone moved between two cradle positions,
later on a Jetson with two IR cameras. **Ear detection is not part of this code**: a detector must supply the matched points.

**To triangulate points, you need only `triangulate.py` and `output/stereo_calib.yaml`.** Everything else calibrates,
checks or reports.

Other documents: `README.md` (setup and commands), `output/report.md` (all measured numbers).

## 1. Quick start

Run from the project root with `.venv/Scripts/python` (Windows) or `.venv/bin/python` (Linux).

```python
import numpy as np
from triangulate import StereoRig

rig = StereoRig.from_yaml("output/stereo_calib.yaml")

# Row i of pA and row i of pB must be the SAME physical point.
# Raw pixels (x, y) in the full-resolution 4284 x 5712 portrait image. Do not undistort or rectify them first.
XA = np.array([[-70.0, 0.0, 400.0], [100.0, 120.0, 450.0]])   # made-up 3D points, to get valid test pixels
pA, pB = rig.project_a(XA), rig.project_b(XA)

res = rig.triangulate(pA, pB)
res.points                              # (N,3) mm, camera-A frame -> equals XA here
res.resid_px                            # (N,2) reprojection residual in A and in B, px
res.dz(0.5)                             # (N,) predicted depth error for a 0.5 px matching error, mm
rig.relative_to_midpoint(res.points)    # (N,3) same points relative to the baseline midpoint M
np.linalg.norm(res.points[0] - res.points[1])   # distance in mm
```

From real images, with ArUco markers as the point source:

```python
from common import find_pairs, load_gray
from markers import make_marker_detector, detect_markers
from triangulate import StereoRig

rig = StereoRig.from_yaml("output/stereo_calib.yaml")
path_a, path_b = find_pairs("scenes", "scene")["scene01"]
det = make_marker_detector()
mA, mB = detect_markers(load_gray(path_a), det), detect_markers(load_gray(path_b), det)   # {id: (4,2) px}
centre = {i: rig.triangulate(mA[i], mB[i]).points.mean(0) for i in sorted(set(mA) & set(mB))}
print(centre[0].round(1))   # expected: about [-68.8, 2.3, 395.5]
```

The second example prints residual warnings. That is expected for these scenes (section 6).

## 2. Conventions

| item | convention |
|---|---|
| units | mm, px; degrees only where a name ends in `_deg` |
| camera frame | OpenCV: x right, y down, z forward. 3D points are in the camera-A frame unless stated otherwise |
| extrinsics | `X_B = R @ X_A + T` |
| camera centres | `C_A = 0`, `C_B = -R.T @ T` ≈ (+80.4, 0.7, −0.5) mm, so B is to the right of A |
| midpoint | `M = (C_A + C_B) / 2`. `relative_to_midpoint` only shifts the origin; the axes stay those of camera A |
| pixels | (x, y) = (column, row), raw (distorted), after EXIF rotation, at calibration resolution (W 4284 × H 5712) |
| image size | `(width, height)`; numpy arrays are `(height, width)` |
| marker corners | ArUco order TL, TR, BR, BL of the printed marker, not of the image. Marker frame: x right, y up, z towards the viewer |

If a detector runs on a resized or cropped image, map its points back to full-resolution pixels first. For a resize
by factor `s`: `x_full = (x + 0.5) / s - 0.5`. For a crop, add the crop offset.

## 3. Core API: `triangulate.py`

It depends only on numpy, OpenCV and SciPy, contains nothing iPhone-specific, and has no side effects on import.

### `StereoRig`

| member | description |
|---|---|
| `StereoRig.from_yaml(path)` | load a calibration file (keys in section 4) |
| `StereoRig(K1, D1, K2, D2, R, T, image_size=None, rect=None)` | build it directly; A and B may have different intrinsics. `rect` is a dict with `R1, R2, P1, P2, Q` |
| `.triangulate(pA, pB, refine=True, warn_px=2.0)` | **main function**, returns a `TriangulationResult`. Undistorts, runs `cv2.triangulatePoints`, then minimises the reprojection error in both images with the full distortion model |
| `.triangulate_linear(pA, pB)` | the linear step only, returns (N,3) |
| `.project_a(X)`, `.project_b(X)` | camera-A 3D points (N,3) → raw pixels (N,2) |
| `.rectify_points(pA, pB)` | raw → rectified pixels `(rA, rB)`. True matches have equal y. Needs `rect` |
| `.relative_to_midpoint(X)` | (N,3) relative to M |
| `.midpoint`, `.centre_a`, `.centre_b`, `.baseline_mm`, `.focal_px` | geometry properties |
| `.K1 .D1 .K2 .D2 .R .T .rect .image_size` | stored calibration |

### `TriangulationResult`

| field | shape | meaning |
|---|---|---|
| `points` | (N,3) | 3D points, camera-A frame, mm |
| `resid_a`, `resid_b` | (N,2) | residual vectors in A and B (projected − observed), px |
| `resid_px` | (N,2) | residual lengths; column 0 = A, column 1 = B |
| `depth` | (N,) | Z, mm |
| `dz(dd)` | (N,) | predicted depth error `Z² · dd / (f · B)` for a disparity error `dd` in px |
| `focal_px`, `baseline_mm` | scalar | f and B used in `dz` |
| `initial_points` | (N,3) | linear estimate before refinement |

`dz` uses the rectified focal length (4344 px), so `dd` is in rectified pixels. With raw pixels (fx ≈ 4019) the error is about 8 % larger.

### Helpers

- `undistort_points(pts, K, D, R=None, P=None)` → (N,2). Works on OpenCV 4 and 5.
- `depth_uncertainty(Z, disparity_err_px, focal_px, baseline_mm)`
- `kabsch(P, Q, scale=False)` → `(R, t, s, rms)` with `Q ≈ s · R @ P + t`
- `plane_fit(X)` → `(normal, centroid, signed_residuals)`

### What `triangulate` does not check

- **Horizontal matching errors are invisible.** A 10 px horizontal error in B at 400 mm moves the point about 5 mm in depth
  and leaves residuals near 0. A low residual is not proof of a correct match. Residuals reveal only vertical errors.
- **Swapped A and B gives negative Z, without an error.** Check `res.depth > 0` and that the depth is plausible.
- **NaN input raises `ValueError`.** Remove missing points first, in both arrays. Empty input returns empty arrays.
- **Residuals above `warn_px` only raise a `RuntimeWarning`.** The points are still returned.

## 4. Data and files

### Input: `data/` (never modify the original images)

| path | content |
|---|---|
| `calib/poseNN_{A,B}.JPG` | 9 ChArUco poses. pose06 moved between A and B, so it is used for the intrinsics only |
| `validate/valNN_{A,B}.JPG` | 2 ChArUco poses, never used in calibration |
| `scenes/sceneNN_{A,B}.jpg` | marker scenes. scene01 and scene02 are the same layout shot twice |
| `ground_truth.csv` | `scene, id_a, id_b, distance_mm, uncertainty_mm, notes`. The current values are the user's rough estimates, with an assumed ±10 mm |

- **Board:** ChArUco 9 × 7 squares, 20 mm squares, 15 mm markers, `DICT_5X5_100` (`common.BOARD`).
- **Markers:** `DICT_4X4_50`, ids 0–4, 40 mm black edge; id 0 is the reference marker.

### Output: `output/`

| file | content |
|---|---|
| `stereo_calib.yaml` | **the calibration to use** (accepted by the user on 2026-12-17) |
| `stereo_calib_<model>.yaml` | one file per distortion model, for comparison |
| `calib_summary.json`, `eval_summary.json`, `scenes_summary.json` | all numbers behind the report |
| `results.csv` | scene results. Rows with `record=marker` hold positions and self-checks; rows with `record=pair` hold distances and errors |
| `report.md`, `run.log`, `vis/` | report, log, images and plots |
| `STOP.md` | exists only if the last calibration failed a limit. Do not use the calibration then |
| `archive_2026-12-16_board11x7/` | results from a retired board. Do not use |

`stereo_calib.yaml` is an OpenCV `FileStorage` file, so read it with `StereoRig.from_yaml`; PyYAML cannot parse it.
Required keys: `K1 D1 K2 D2 R T`. Optional: `image_size` and `R1 R2 P1 P2 Q`. It also holds `E`, `F`, the board parameters,
the distortion model and the RMS values. Distortion order is `k1, k2, p1, p2, k3`.

Current values: fx 4019.3, fy 4021.5, cx 2159.6, cy 2823.3 px; baseline 80.38 mm; A-to-B rotation 0.35°.

### Structures passed between modules

| structure | form |
|---|---|
| image pairs, `find_pairs(folder, prefix)` | `{"scene01": (path_A, path_B), ...}` |
| marker detections, `detect_markers` | `{id: (4,2) float64 px}` |
| board detection, `CharucoDet` | `ids (N,)`, `corners (N,2)`, `marker_ids`, `marker_corners` |
| board detections, `detect_folder` | `({"pose01": {"A": CharucoDet, "B": CharucoDet}, ...}, pairs)` |
| calibration, `calibrate_all` | `{"intr": {K, D, rms, std, per_view, ...}, "stereo": {R, T, E, F, rms, baseline, ...}}` |
| ground truth, `load_ground_truth` | `{(scene, id_a, id_b): {"d": mm, "u": mm, "notes": str}}` with `id_a < id_b` |

## 5. Other modules

Run order: `calibrate.py` → `evaluate.py` → `markers.py` → `report.py`. Each script overwrites its own outputs.
**`calibrate.py` overwrites `stereo_calib.yaml`**, so do not run it just to triangulate.

**`common.py`**: shared helpers and constants (`BOARD`, `MARKER_EDGE_MM`, paths).
- `load_gray(path)`, `load_color(path)`: always load images with these. They apply the EXIF rotation; the files are stored in landscape.
- `find_pairs`, `check_image_sizes`
- `make_charuco_detector`, `detect_charuco`, `common_ids(detA, detB)` → `(ids, cornersA, cornersB)`, `board_points`
- `save_json`, `load_json`, `rot_angle_axis`, `downscale`

**`calibrate.py`**: calibration from the board images. Options: `--exclude pose01`, `--keep-moved`.
- `detect_folder`, `calibrate_intrinsics`, `calibrate_stereo`, `calibrate_all`
- `make_rig(cal, size)` → `StereoRig` including rectification
- `row_errors`, `holder_repeatability`, `pair_diagnostics` (finds non-flat boards and pairs that moved)
- Limits: intrinsic RMS ≤ 2 px, baseline 80 ± 3 mm, mean row error ≤ 1.5 px. The user relaxed the first and last from 1 px.
  Exit codes: 0 = ok, 2 = image sizes differ, 3 = a limit failed.

**`evaluate.py`**: accuracy on the board.
- `evaluate_board_pose(rig, detA, detB, board)`: triangulated vs known board distances
- `lopo(...)`: leave-one-pose-out test

**`markers.py`**: marker scenes. Options: `--calib`, `--gt`.
- `make_marker_detector`, `detect_markers`
- `marker_checks(X)`: edges, diagonals, planarity and pose of one marker from its 4 triangulated corners
- `mono_pose(pA, K, D)` → `(R, t, max_residual)`: marker pose from a single image
- `estimate_b_tilt(rig, pA, pB)`: pitch and roll of camera B relative to the calibration. Also returns a corrected `rig`.
  It cannot find yaw, which is the rotation that changes the depth scale
- `evaluate_scene(rig, name, mA, mB, gt)`: all of the above for one scene

**`report.py`**: builds `output/report.md` from the JSON files, `report_notes.md` and `report_notes_scenes.md`.
Edit the notes files, not `report.md`.

## 6. Accuracy and known limits

| test | result |
|---|---|
| validation board at 25 and 41 cm | distance error RMS 0.13 and 0.29 mm, max 0.89 mm |
| leave-one-pose-out, 21–60 cm | distance error RMS 0.66 mm, max 3.4 mm; scale error up to 1.4 % (pose04) |
| 40 mm marker edges in scenes, ids 0, 1, 2, 4 | 39.6–40.8 mm |
| same scene shot twice | distances differ by up to 6.5 mm, absolute positions by up to 8.4 mm (mostly Z) |
| scene distances vs rough reference | all within 10 mm (max 9.7 mm), but the reference itself is only about ±10 mm |

The board tests cover distances up to about 170 mm. **≤ 10 mm in a real scene is likely but not proven**, because no scene
has an accurate reference yet. Do not report it as verified.

1. **The A-to-B pose is not repeatable with the phone cradle.** This is the largest error source. Mean row errors were
   11.5 px (scene01) and 28.7 px (scene02), against about 1 px in calibration. Small yaw changes scale all depths: about
   0.1° gives 1 % at 45 cm.
2. **Check the row error for every new pair:**
   ```python
   rA, rB = rig.rectify_points(pA, pB)
   row_err = np.abs(rA[:, 1] - rB[:, 1]).mean()   # ~1 px is good; above 3 px, treat the 3D result as degraded
   ```
   Use points spread over the image. A large value means wrong matches or a changed A-to-B pose.
3. **Do not "fix" a pair by fitting all of R and T to its own points.** This was tried: yaw is poorly constrained, and the
   marker edges shrank to 35–38 mm. Use an object of known size in the scene, or recalibrate.
4. **Calibrated range:** depth about 20–60 cm, image rows about 800–5000, not the frame corners. Marker id 3 (27 cm,
   defocused, in a corner) has edges of 38–42 mm.
5. **Focus must match the calibration.** Refocusing changes the intrinsics.

## 7. Typical tasks

**Add ear landmarks.** Detect the same landmarks in A and B and return two (N,2) arrays in the same order, in
full-resolution pixels. Drop landmarks missing in either view, check the row error, then call `rig.triangulate`.
At 400 mm, a 2 px horizontal mismatch costs about 1 mm in depth, and a 10 px mismatch about 5 mm. So consistent landmark
placement between the two views matters most.

**Evaluate a new scene.** Save `sceneNN_A.jpg` and `sceneNN_B.jpg` in `data/scenes/`, optionally add rows to
`ground_truth.csv`, then run `markers.py` and `report.py`. The `scene` name must match the file name.

**Move to the Jetson with two IR cameras.**
- `triangulate.py` works unchanged and already supports different intrinsics for A and B.
- `calibrate.py` does not: it assumes one physical camera, pools the A and B views, and uses the same K and D for both.
  Calibrate each camera separately, then run the stereo step with `K1, D1, K2, D2`. Change `make_rig`,
  `calibrate_stereo` and `holder_repeatability` accordingly.
- Update `NOMINAL_BASELINE_MM` in `common.py` and the limits in `calibrate.py`. Trigger both cameras at the same time.
- Recalibrate for the new cameras. Do not reuse this `stereo_calib.yaml`.

## 8. Not done yet

- Ear detection and matching.
- A scene with an accurate reference (1–2 mm), to prove the 10 mm target.
- Separate intrinsics for two cameras in `calibrate.py`.
- Automated tests.
