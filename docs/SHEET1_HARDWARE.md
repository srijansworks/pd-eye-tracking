# Running the software on the parts we bought (Sheet 1, revised Nov 28)

*Written 2026-11-30 before the parts arrived. Everything below runs end to end on simulated data and fake
devices; nothing has run on the real hardware yet. Research prototype, not a medical device.*

Parts: two **XIAO ESP32S3 Sense + OV2640** (75 mm ribbon, 130°), the **EyeTrackVR V5 IR LED kit**, one
**M5StickS3** wrist band, a power bank, a USB-C splitter, 32 GB microSD cards. The original software was designed for
a 120 fps global-shutter OV9281 USB camera (`docs/GLASSES_CAMERA_SPEC.md`); this page is how the bought parts plug in.

## The whole visit
```
 XIAO + OV2640 ──Wi-Fi MJPEG──▶ eyetrack record ──▶ <visit>/eye/measurements.json ─┐
 (firmware/xiao_eye_cam)        (laptop shows the dots)                               │
 M5StickS3 band(s) ──Wi-Fi UDP──▶ pdml.wrist_protocol ──▶ <visit>/wrist/ ───────────────┼─▶ pdml.visit ─▶ one session in
 (firmware/m5stick_wrist)        (guided PADS tasks)                                    │    (upload)      the backend
 phone in pocket ──CSV export──▶ <visit>/gait/Accelerometer.csv ────────────────────────┘    report.txt  + report.json
```
Run on one laptop, the eye and wrist data share the laptop's clock, so no sync tap is needed.

```bash
# 1. glasses (laptop in front of the participant, head still)
cd eye-tracking
.venv/bin/eyetrack check-camera --camera http://<xiao-ip>:81/stream --camera-type ir --ir-method fast
.venv/bin/eyetrack record --out ../ml/recordings/visit01/eye --camera http://<xiao-ip>:81/stream \
    --camera-type ir --ir-method fast --screen-width-cm 28 --distance-cm 50 --label P01
# 2. wrist band(s): ~3 min, spoken instructions
cd ../ml
../eye-tracking/.venv/bin/python -m pdml.wrist_protocol --out recordings/visit01/wrist --say
# 3. gait: phone in the front trouser pocket, record with a sensor-logging app (e.g. Sensor Logger), walk 30+ s,
#    export the accelerometer CSV into recordings/visit01/gait/
# 4. report + upload everything into one session
../eye-tracking/.venv/bin/python -m pdml.visit recordings/visit01 --participant P01 --upload
```

## Practise without hardware
- **Whole-visit dry run (do this first, and after any code change):**
  `cd ml && ../eye-tracking/.venv/bin/python -m pdml.dry_run` (~2.5 min; `--full` for all 11 wrist tasks).
  Simulated OV2640 glasses video goes through the real tracker. Two fake M5StickS3 bands send real UDP packets,
  with gravity, noise, 2% packet loss and a 5 Hz left tremor, through the guided protocol. A fake phone walk goes
  through the gait pipeline. Then `pdml.visit` builds the report and prints PASS/FAIL checks. Batches are marked
  `is_synthetic`. Add `--upload --participant SYN-101` to also test the hosted backend (needs the visit-laptop
  key below).
- **Fake wrist bands on their own:** `python -m pdml.fake_stick`, then run `pdml.wrist_protocol` in a second terminal.
- **Fake glasses camera (practise the on-screen `eyetrack record` flow):**
  `python -m eyetrack.nearir.fake_stream --fps 30 --size 400x296` serves synthetic IR eye video exactly like the
  XIAO firmware; use `--camera http://127.0.0.1:8081/stream`. The fake eye doesn't follow the dots, so its numbers
  mean nothing. It checks the window, keys and files.
- **Simulated glasses recording:** `eyetrack simulate-glasses --out <visit>/eye --fps 30`.
- **Upload key for visits:** an `eye` device key is refused for wrist and gait data. Run
  `supabase/admin/add_visit_laptop_key.sql` once (modality `other`) and put that key in `eye-tracking/.env`.
  `web/tests/api.test.ts` sends the real Python wrist and gait batches (`docs/examples/`) through the real ingest route.
- **CI:** `.github/workflows/tests.yml` runs the eye, ML and web tests on every push.

## Eye: firmware/xiao_eye_cam
Our own firmware rather than a generic camera server, because the tracker needs **fixed exposure and gain**
(auto-exposure changes brightness and frame rate mid-recording) and greyscale at the highest frame rate.
- Serves `http://<ip>:81/stream` (MJPEG); prints the IP on the serial monitor (115200 baud).
- Tune live without reflashing: `http://<ip>/control?exposure=300&gain=4`; `http://<ip>/status` shows fps.
- `FRAME_SIZE` defaults to CIF (400x296). `check-camera` reports `pupil_found_fraction` (want > 0.9),
  `pupil_diameter_px_median` (want ≥ 20) and `effective_fps`, with advice.
- Why streaming and not the SD card: saccade, antisaccade, pursuit and light-reflex results are timed against
  the moment each dot or flash appears on the laptop screen, so the camera must be live during `eyetrack record`.
  SD video (`eyetrack video`) gives only pupil size, blinks and fixation stability.
- Frames are timestamped when they reach the laptop, so Wi-Fi delay variation (5-30 ms, estimate) adds latency noise.

### What the OV2640 can and cannot measure
OV2640 datasheet: about 30 fps at 800x600 and 60 fps at 400x296; through the ESP32 and Wi-Fi it will be lower.
`features.py` flags results below 120 fps (`low_fps`, `low_temporal_resolution`) and below 250 fps
(`undersampled`) and lowers their confidence.

**Simulation study** (`python -m eyetrack.nearir.hardware_study`, `eye-tracking/results/hardware_study.json`): the full
eye_v4 protocol through a synthetic OV2640 (rolling shutter, JPEG, low contrast, 130° lens) and the real tracker
(`--ir-method fast`), 2 seeds per setup, error = measured − truth. Lens distortion, real lids/lashes, LED glare and
Wi-Fi frame drops are NOT modelled, so real errors will be larger.

| Setup | Pupil | Anti-error | Anti-latency | Saccade latency | Peak velocity | Pupil size | PLR latency | PLR amplitude | Blink rate |
|---|---|---|---|---|---|---|---|---|---|
| OV9281 plan, 120 fps | 36 px | -0.04 | +2 ms | +3 ms | -27% | +0.3% | +18 ms | -0.01 | 0% |
| CIF 400x296, 20 fps, 24 mm | 15 px | -0.02 | -13 ms | -21 ms | -78% | +3% | -36 ms | -0.16 | -1% |
| CIF 400x296, 30 fps, 24 mm | 15 px | +0.01 | -14 ms | -14 ms | -67% | +3% | -111 ms | -0.16 | +1% |
| CIF 400x296, 45 fps, 24 mm | 15 px | -0.02 | +4 ms | -7 ms | -52% | +4% | +11 ms | -0.11 | +4% |
| **CIF 400x296, 30 fps, 16 mm** | 23 px | +0.01 | -5 ms | -12 ms | -67% | +2% | -11 ms | -0.06 | -1% |
| VGA 640x480, 20 fps, 24 mm | 25 px | 0.00 | -36 ms | -33 ms | -78% | +1% | +14 ms | -0.04 | -18% |
| **VGA 640x480, 30 fps, 24 mm** | 25 px | +0.01 | -19 ms | -20 ms | -67% | +1% | +5 ms | -0.04 | -2% |

(PLR amplitude truth is about 0.30. Latency truth: saccade about 194 ms, PLR 240 ms.)

What this means:
- **The pupil must be ≥ ~23 px in the image** (`check-camera` reports `pupil_diameter_px_median`): CIF with the camera
  ~16 mm from the eye, or VGA at ~24 mm. Below 20 px the light reflex is a few pixels: amplitude reads about half
  and latency is erratic, so the software flags it `small_pupil` and trusts it less.
- **Frame rate: ≥ 30 fps.** At 20 fps latencies read 20-35 ms short and VGA blinks are undercounted.
- **Robust at every setting:** antisaccade error rate (the strongest published PD marker we score), saccade and
  pursuit gain, pupil size, blink rate.
- **Latencies read 5-20 ms short** at 30+ fps. That's a constant offset of this hardware: score them against healthy
  volunteers measured on the same glasses (`pdml.assess --reference`), never against published lab values.
- **Peak velocity is not credible** at any OV2640 setting (-50 to -78%). Don't claim square-wave jerks or catch-up
  saccades either.

Fixed while running this study: blinks were undercounted 28-59% below 45 fps (now detected from pupil-confidence
dips, like the Pupil Labs blink detector), and a blink near a flash could shift the light-reflex latency by 200 ms.

Other OV2640 limits: rolling shutter (the pupil skews during fast saccades), a colour sensor with weaker 850 nm
response than a mono sensor, and the 130° lens (at 3 cm and 640 px wide, a 4 mm pupil is about 20 px; mount
closer or use a crop). The lens distorts, so `--mm-per-px` pupil sizes need a distortion calibration first.

**Buy an 850 nm IR-pass filter** (e.g. Commonlands CBP850, about $9; check that it fits the lens). Removing the
IR-cut filter lets IR in, but visible light still gets through, so the image changes with room light.

### Pupil network on OV2640 images: fine-tune it
`pupilnet.pt` was trained on LPW eye cameras. OV2640 frames will look different (JPEG, rolling shutter, no filter).
```bash
cd eye-tracking
.venv/bin/python -m eyetrack.nearir.label ../data/own/p1/eye01.avi --step 10   # click the pupil centre
.venv/bin/python -m eyetrack.nearir.nn_data --data ../data/own --out ../data/own_cache --test-people p3 --val-people p2 --train-step 1
.venv/bin/python -m eyetrack.nearir.nn_train --cache ../data/own_cache --init models/pupilnet.pt \
    --lr 3e-4 --epochs 6 --out models/pupilnet_ov2640.pt
```
One folder per person; a few hundred labelled frames from 3+ people is a start. Eye videos come from
`eyetrack record --save-video --consent-confirmed`. The base model is CC BY-NC (from LPW).

The software tracks one eye; the second XIAO is a spare or a later two-eye build.

## Wrist: firmware/m5stick_wrist + pdml.wrist_protocol + pdml.wrist_model
- Firmware: 100 Hz, accel in g, gyro in deg/s, UDP to the laptop; set `WRIST` to `"left"` or `"right"` in
  `secrets.h`. Two sticks can stream at once (one per wrist).
- `pdml.wrist_protocol` walks the wearer through the 11 PADS tasks (rest, rest + counting, three held postures,
  five actions, rhythm tapping; `--quick` = 4 tasks). The instructions are our reading of the PADS task names:
  check them against the PADS paper before a real study.
- `pdml.wrist_batch` removes duplicate packets, counts lost samples, resamples to exactly 100 Hz, converts the gyro
  to rad/s, cuts out each task and builds one schema-valid batch per band.
- `pdml.wrist_model` (`ml/models/MODEL_CARD.md`) runs our band's data through the same feature code as PADS
  (`pads.aggregate`). Replaying real PADS people through the band's data format gives the same probability
  as scoring them directly. It uses the two-wrist model when there is a left and a right band, otherwise the
  one-wrist model.

| PADS, AUC [95% CI], logistic regression / gradient boosting | Two wrists | One wrist (random) |
|---|---|---|
| Parkinson's vs healthy | 0.88 [0.84-0.92] / 0.85 [0.81-0.90] | 0.83 [0.79-0.88] / 0.85 [0.81-0.89] |
| PD caught at 90% specificity | 72% / 54% | 60% / 65% |
| Parkinson's vs other movement disorders | 0.70 [0.64-0.75] / 0.72 [0.66-0.77] | 0.67 [0.60-0.73] / 0.70 [0.63-0.76] |

### Will the PADS model work on our band? (`python -m pdml.device_study`, `ml/results/device_study.json`)
Real PADS patients (355: 276 PD, 79 healthy), turned into "M5StickS3-like" data. In every cross-validation fold the model
is trained on clean PADS people and tested on held-out people's band-like data (the way it will be used). Besides AUC
(ranking), it checks what one person's report shows: accuracy at the 0.5 line and how many people's score crosses 0.5
compared with their clean data ("flipped").

| Condition | Two wrists: AUC / acc@0.5 / flipped | One wrist: AUC / acc@0.5 / flipped |
|---|---|---|
| clean (Apple Watch) | 0.882 / 0.787 / – | 0.852 / 0.719 / – |
| + gravity (raw accel) | 0.885 / 0.814 / 5.6% | 0.861 / 0.734 / 3.7% |
| + gravity, removed by `remove_gravity` | 0.882 / 0.780 / **1.4%** | 0.854 / 0.721 / **0.8%** |
| + sensor noise 1 mg (≈ datasheet) | 0.881 / 0.790 / 0.8% | 0.858 / 0.717 / 0.8% |
| + sensor noise 2 mg | 0.883 / 0.787 / 2.5% | 0.855 / 0.733 / 2.0% |
| + 5% Wi-Fi packet loss and a loose strap | 0.886 / 0.773 / 7.3% | 0.850 / 0.713 / 6.8% |
| all of the above | 0.875 / 0.785 / 8.5% | 0.818 / 0.718 / 12.7% |
| all of the above, gravity removed | 0.871 / 0.730 / 9.0% | 0.814 / 0.721 / 9.9% |

What this means:
- **Ranking survives** (AUC 0.81-0.88), but **individual scores move**: with everything combined, about 1 in 10 people
  lands on the other side of 0.5. Don't present 0.5 as a cut-off; report the score with that uncertainty, and calibrate
  it against healthy volunteers recorded on our own band.
- **Gravity is certain on our band and is now removed automatically** (`wrist_batch` runs `remove_gravity` whenever the
  data contains ~1 g; recorded as `gravity_removed` in the batch quality). It brings flips from 5.6% to 1.4%.
- **Noise alone is small.** Packet loss and a loose strap matter more: strap the band snug, and check the
  `dropped_samples` flag (> 2% lost).
- The real band's noise is unknown until it arrives: `pdml.wrist_protocol` now starts with 10 s of the band lying on the
  table and stores `noise_floor_acc_rms_g` (compare with 0.001-0.002 g here).
- Assumptions (not measured): noise 1-2 mg plus 0.5 deg/s gyro bias, 5% loss, 20 Hz strap resonance, random wrist
  orientation. Real-world errors could be bigger or smaller.

A second M5StickS3 ($31.90, Sheet 1 row 12) on the other wrist enables the two-wrist model. These are Apple Watch
numbers; our velcro-strapped stick is a different sensor, so its probability isn't calibrated until we have our own data.

## Gait: pdml.gait
No app of our own: any sensor-logging app that exports accelerometer CSV works (time in ns/ms/s + x/y/z).
Measures cadence, step-time variability and step/stride regularity (autocorrelation method). There is no gait model,
so gait appears in the report as context only.

## Power
Power bank → USB-C splitter → both XIAOs and the IR board. Check that the IR kit's board takes 5 V over USB-C,
and that the power bank doesn't switch itself off at low current (test with only the IR board connected).

## Eye safety
Assemble the V5 IR kit exactly as documented. A mentor must review it against IEC 62471 before anyone wears it.
Don't replace it with homemade LEDs.

## First day the parts arrive
1. Flash `firmware/xiao_eye_cam` (Arduino, board XIAO_ESP32S3, PSRAM "OPI PSRAM"); first with the stock camera.
2. `eyetrack check-camera --camera http://<ip>:81/stream --camera-type ir`: note `effective_fps`.
3. Swap in the 75 mm OV2640, remove its IR-cut filter, add the IR kit (mentor present), focus at the eye distance,
   tune exposure/gain at `/control` until `pupil_found_fraction` > 0.9.
4. Flash `firmware/m5stick_wrist`, run `pdml.wrist_protocol --quick`, then `pdml.wrist_model predict`.
5. Record a full visit on a team member and run `pdml.visit`. If the report says `WRIST RESULT NOT USED`, the
   band's features are far outside PADS: check the strap, the task timing and the units before anything else.

## Still open
- Firmware compiles cleanly (2026-11-30, `--warnings all`): `xiao_eye_cam` with esp32:esp32 4.0.0, board `XIAO_ESP32S3:PSRAM=opi`; `m5stick_wrist` with m5stack:esp32 3.3.7, board `m5stack_sticks3`, M5Unified 0.3.1. Neither has run on a device yet.
- Glasses CAD (`hardware/glasses.scad`) is still drawn for the OV9281; the OV2640 head and XIAO need new mounts.
- The wrist and gait results aren't validated on our own devices, and there's no gait model.
- The eye markers that depend on our hardware (latencies, PLR) need a healthy reference group measured on our
  own glasses before `pdml.assess` scores them.
