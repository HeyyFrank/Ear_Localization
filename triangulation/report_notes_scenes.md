## Summary (2026-12-17, scene01 and scene02)

The two scenes show the same marker layout, shot twice. Markers are at 27–58 cm. All 5 ids are found in both views of both scenes.

**Distances to id 0 compared with the rough reference.** The reference values are estimates rounded to 1 cm, so ±10 mm is assumed.

| pair | reference | stereo scene01 | stereo scene02 | mono (A only) | stereo × edge scale |
|---|---|---|---|---|---|
| 0–1 | ~310 | 307.0 (−3.0) | 310.7 (+0.7) | 306.9 | 308.0 / 308.2 |
| 0–2 | ~290 | 295.6 (+5.6) | 299.7 (+9.7) | 296.9 | 296.6 / 297.3 |
| 0–3 | ~250 | 243.4 (−6.6) | 246.5 (−3.5) | 244.4 | 244.2 / 244.5 |
| 0–4 | ~200 | 198.6 (−1.4) | 201.1 (+1.1) | 199.4 | 199.2 / 199.5 |

- **Against the reference:** all 8 comparisons are within 10 mm (largest: +9.7 mm, pair 0–2 in scene02). A ±10 mm reference cannot prove a 10 mm accuracy, though. For 0–2, every method gives 296–300 mm, so the "~29 cm" estimate is probably about 6 mm short.
- **Self-check with no reference needed:** the triangulated 40 mm marker edges come out at 39.6–40.4 mm (scene01) and 39.8–40.8 mm (scene02) for ids 0, 1, 2 and 4. That is within about 2 % per edge at 29–58 cm (1 % in scene01). Planarity is ≤ 0.2 mm.
- **id 3 is the weak marker.** Its edges measure 37.9–42.2 mm and its residuals are 17–23 px. It is the closest marker (27 cm), tilted 41° to the view and visibly defocused. In image A it sits in the bottom-right corner (rows 4300–5100), which the calibration board never covered.

**Main finding: camera B was not where the calibration put it.**
- **Row errors:** after rectification, matching corners are 11.5 px (scene01) and 28.7 px (scene02) apart vertically. During calibration the figure was about 1 px.
- **Tilt:** fitting a rotation of camera B to the markers gives a pitch of −0.13° (scene01) and −0.33° (scene02), and a roll of −0.04° in both, relative to calibration. Between the two scenes the marker corners in the A images agree within 1 px (except the defocused id 3, up to 5 px), so it is B that changed from scene01 to scene02. The row error itself only shows that the A-to-B pose differs from calibration. pose06 in the calibration set showed the same thing.
- **Effect on distances:** vertical misalignment barely changes them; correcting pitch and roll moves them by at most 1.3 mm. A matching small turn of B about the vertical axis (yaw) does change them, because it shifts horizontal disparity. That shift scales every distance.
- **Scale difference between the scenes:** scene02 measures every distance 2.6–6.5 mm (≈ 1.3 %) longer than scene01, and its marker edges are ≈ 1 % too long. Rescaling each scene so the marker edges are 40 mm brings the two scenes within 1.2 mm of each other. That points to a yaw difference of about 0.1° between the two B shots (inferred, not measured directly). 0.1° of yaw is about 1 % of scale at these distances.
- **What it means for the budget:** the cradle's B repeatability, not the calibration or the triangulation, sets the accuracy here. It uses about 3–6 mm of the 10 mm budget at 30–47 cm.

**Absolute positions change more than distances.** Between the two shots the camera-A position of the same marker moves by 2.8–8.4 mm, almost all of it in depth Z and largest for the farthest marker (id 2, 58 cm).

**Stereo vs mono:**
- For these flat, frontal, 40 mm markers at 30–58 cm, mono pose from image A agrees with the scene01 stereo distances within 1–2 mm. Between the two shots it is even more repeatable, because the A images are nearly identical.
- Mono is clearly worse only on the 1–3 pair: 7–10 mm off. That pair involves the oblique, blurred id 3.
- Mono needs an object of known size and shape. Stereo is needed for points with no known geometry, such as ear landmarks. With a rigid two-camera rig, the cradle error disappears and the board tests are the better guide: max 3.4 mm on distances up to about 170 mm in leave-one-pose-out. The scale error per held-out pose is mostly below 0.5 %, but 1.0 % for pose03 and 1.4 % for pose04.

**Verdict:** **probably within 10 mm** for distances up to about 470 mm at 27–58 cm, but **not proven** by an independent reference. The evidence is the marker self-check (within about 2 %), the agreement with mono and the scene-to-scene spread (≤ 6.5 mm).

**Recommendations:**
1. **Steady the B shot.** Don't touch the phone to shoot: use the 3 s self-timer or a remote (earbud volume button, Apple Watch, Bluetooth shutter). Seat the phone the same way, pushed against the same stops. Check the row error right after shooting: `markers.py` prints it and warns above 3 px. Aim for < 3 px.
2. **Get a real reference.** Put the markers along a tape measure lying on the table, pointing away from the camera (e.g. every 50 mm from 250 to 550 mm). Or use markers on a rigid sheet or box measured once with a steel ruler or calipers. Put the ruler-checked value and its uncertainty (1–2 mm) in `ground_truth.csv`.
3. **Stay in the calibrated area.** Keep markers in rows ~800–5000 of the portrait frame and away from the corners. Keep them near the focus distance; ~27 cm is already soft.
4. **Marker id 0 is stuck on rotated 180°.** Its corner 0 is bottom-right in the image, so the id-0 frame has x pointing left and y pointing down in the image. The table also gives offsets in camera-A axes. Re-stick it upright if you want the id-0 axes to follow the image.
