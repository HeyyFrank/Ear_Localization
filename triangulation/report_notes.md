## Summary (calibration session of 2026-12-17, board charuco_board_small_9x7_20mm)

The calibration images were renamed in capture order (`output/calib_rename_map.csv`): 9 pairs, pose01–pose09.
The previous session (11×7 / 25 mm paper board) is archived in `output/archive_2026-12-16_board11x7/`.

**Both stop gates that failed under the original 1 px limits fail only marginally. On held-out data the 3D accuracy is far inside the 10 mm target. The calibration was accepted with relaxed gates (see Decision).**

| gate | result | limit |
|---|---|---|
| image sizes | all 22 equal, 4284 × 5712 | equal |
| intrinsic RMS | **1.51 px** (5-param model) | 1 px originally, 2 px accepted |
| \|T\| − 80 mm | 80.38 mm → +0.38 mm | ±3 mm |
| rectified row error (mean) | **1.00 px** calibration poses, 0.91 px validation | 1 px originally, 1.5 px accepted |

| accuracy on known geometry (chosen model) | result |
|---|---|
| validation val01 (Z ≈ 25 cm) | corner-distance RMS 0.13 mm, max 0.43 mm; plane RMS 0.15 mm |
| validation val02 (Z ≈ 39–43 cm) | corner-distance RMS 0.29 mm, max 0.89 mm; plane RMS 0.23 mm |
| leave-one-pose-out (8 folds, Z 20–60 cm) | RMS 0.66 mm, max 3.4 mm (worst: pose03 at 60 cm and pose04) |
| depth vs. single-image PnP | +0.1 to +1.9 mm |
| baseline across LOPO folds | 80.26–80.53 mm |

**What changed compared with the previous session:** the board is now flat. The triangulated board deviates from a plane by
0.15–0.45 mm RMS, against 1–2.4 mm before. The corners also cover far more of the frame: rows ≈ 800–5000 of 5712, against 1460–3150.
As a result intrinsic RMS fell from 4.2 to 1.5 px, |T| is 80.4 mm, R is 0.35°, and held-out board-distance errors fell 3–4×.
With this coverage the 5-parameter model (k3) is now determined (k3 = 1.04 ± 0.04) and wins leave-one-pose-out clearly:
0.66 mm RMS / 3.4 mm max, against 0.94 / 5.4 mm for model 1.

**pose06 moved between A and B.** Its raw vertical disparity deviates by +21 px from the other pairs, and its rectified rows are
off by 17 px. `calibrate.py` now detects such pairs automatically and uses them for intrinsics only: each image is still a valid
single view, but the pair is excluded from stereoCalibrate and from the LOPO test folds. Use `--keep-moved` to override.

**Why intrinsic RMS stays at ≈ 1.5 px.** It is not the distortion model: rational and thin-prism models only reach 1.39 px,
with absurd coefficients (k1 ≈ −8, k2 ≈ +45). It is not the corner refinement either: sub-pixel windows from 10 to 15 px give the
same result. Zoomed crops show the top edge of every black square smeared while the bottom edges are sharp. This is a print or
surface artifact (toner/ink bleed, or a sheen on the paper), and it shifts individual saddle points by 1–3 px. On top of that, the
board's residual unevenness of ≈ 0.2 mm becomes ≈ 1 px at 25–40 cm on a tilted view. The same corner noise produces the 1.0 px
mean row error. The per-pose signed row offsets are all within ±0.8 px, so the cradle itself is repeatable in pitch/roll.
(The per-pose PnP estimate of T_AB in the table below scatters by several mm. That is single-image PnP noise on a small board,
not holder motion: the stereo rows and the 0.27 mm spread of |T| across folds show this.)

**Remaining limits of this calibration:**
- No validation pose beyond 43 cm. The only far data point is pose03 at 60 cm (LOPO: 1.1 mm RMS, 3.4 mm max),
  which is still well inside 10 mm. Predicted Δz at 60 cm is 0.6 mm for a 0.5 px disparity error and 2.2 mm for 2 px.
- Uncovered regions: the top ≈ 14 % and bottom ≈ 12 % of the frame, the four corners, and a thin band at rows ≈ 2750–2970.
  Keep scene markers out of the extreme corners.

## Decision (2026-12-17)

**Calibration accepted** (option A). The intrinsic RMS gate is relaxed to 2 px and the mean row-error gate to 1.5 px for this
iPhone/print setup. The 1 px gates stand in for accuracy, and accuracy was measured directly on held-out data: ≤ 0.9 mm on both
validation poses and ≤ 3.4 mm in leave-one-pose-out, against a 10 mm target. `output/stereo_calib.yaml` is the calibration to use
for the scenes.

Rejected alternative (option B, a reshoot for a strict pass): a sharp matte print on glass or aluminium, 12–15 static pairs reaching
the frame corners and 50–60 cm, plus a validation pose at about 60 cm.
