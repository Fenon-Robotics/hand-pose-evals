# FenHands tracking and calibration

[Evaluation](https://fenon-robotics.github.io/hand-pose-evals/) · [Metric comparison](archive/fenhands.csv) · [Entry point](fenhands.sh) · [Tracking policy](fenhands.py)

FenHands tracks 21 joints for each hand in a calibrated video. The offline policy selects its processing path from camera calibration. Comparison with [HART-21](https://humynlabs.ai/humyn-hart-21) uses different evaluation samples.

## Run on this host

Use a new output filename and a rectified RGB clip with constant calibration. For each video, supply a camera file with `K`, `size`, `frame_ids` and `fps`. See the [camera file specification](FUSION.md#run-the-installed-model).

```bash
cd /home/ubuntu/fenon-handpose/humyn
./fenhands.sh data/events/EHLE/d07cb52f.mp4 camera.npz runs/my_contact_prediction.npz
./fenhands.sh data/studio/GigaHands/p047-folder.mp4 studio_camera.npz runs/my_studio_prediction.npz
```

The script runs [ViDiHand2](https://fenon-robotics.github.io/ViDiHand-fenon/), [NVIDIA EgoHand-v1](https://huggingface.co/nvidia/EgoHand-v1) and [FAH-H](https://github.com/noahcao/FAH) serially under the host GPU lock, then runs extra views according to camera calibration. It requires short clips that fit into memory and uses future frames. The backbone weights are frozen. The FAH license limits use to noncommercial research. See the [data and licensing notes](TRACKING.md#data-and-licensing-limits).

Use the `valid` mask before reading `xyz` in camera metres or `xy` in pixels. Slots are anatomical left and right. Each pose has 21 joints starting at the wrist. `box` encloses projected joints. `surface_box` estimates the visible extent for matching. Reported 3D AP uses the former and EHLE uses the latter. On wide views, `reassociated` flags side permutations, `bridged` identifies inferred missing observations, `visibility` estimates the fraction of sampled skeleton points visible relative to the other hand, and `box_update` records the detector weight. On the calibrated studio route, `view_update`, `view_confidence` and `view_agreement` describe the three FAH poses.

## How the tracker works

- [Contact tracking](contact_tracking.py) solves a two-state sequence optimization across visible observations, including intervals with only one hand. Transition costs use palm translation, wrist-to-knuckle orientation, elapsed time, visibility changes and side changes. A gap longer than 320 ms breaks transition dependence. The image position of the left hand can cross the right hand.
- [Image evidence](observed_boxes.py) comes from original and reflected RT-DETR views before crop smoothing. A missing pose requires nearby observations on both sides of the gap, compatible motion and orientation, and supporting detector or auxiliary pose evidence. Unbounded gaps and gaps over 350 ms stay missing. This uses the observation-based recovery idea from [OC-SORT](https://arxiv.org/abs/2203.14360). The tracker operates in the camera frame and does not reconstruct the world trajectory studied in [HaWoR](https://arxiv.org/abs/2501.02973).
- When hand surfaces overlap, samples along bones and across the palm estimate relative depth and visible extent. The system matches candidate boxes to those extents one-to-one per view. It smooths the residual displacement to limit lag. Fully occluded joints lack direct image evidence. Inter-hand depth does not account for an occluding tool.
- [Additional FAH views](view_ensemble.py) use reverse time with reflection or a half-turn. Reflection swaps anatomical side and a half-turn preserves it. The [studio estimator](studio_pose.py) maps outputs back to the original camera, requires multi-view agreement for changes, averages depth and image rays separately, and blends a robust local linear trajectory estimate at half weight. An image head consistency score helps rank detections. A different scoring rule based on the frame boundary is reported as a post-hoc diagnostic only.
- [Calibration](fit_studio.py) tested a rotation-equivariant pose correction and a learned detection score. Holding out each of 36 calibration subjects for the new heads selected zero gain for both. The existing calibration remained fixed. The studio pose corrections use training subjects in the same camera family. The six additional calibration checks are development data. The 15-window evaluation has different subjects. The camera routing logic receives no source name or reference information.

## Reproduce the measurements

From this directory, run `./rerun_v3.sh runs/fenhands`. It checks the frozen files, runs 45 unit tests, rebuilds both trackers on all 78 windows from saved network outputs, evaluates them, and writes the results to `runs/fenhands`. It also checks the two GPU example files if present. The results include `summary.json`, per-window predictions, `ehle/previous.json`, `ehle/fusion.json`, `ehle/paired.json`, `validation.json`, `V3_RESULTS.md` and `HART21_V3.csv`. Here `previous` denotes v2 with forward depth and `fusion` denotes FenHands. Use [benchmark_v3.py](benchmark_v3.py) for scoring and [validate_v3.py](validate_v3.py) for controlled failures and identical-pair checks.

To rebuild the extra inputs, begin with the [installed v2 models, caches and data](TRACKING.md#verify-or-reproduce) in a separate workspace. The event script prepares the eight additional clips and writes new v1 and v2 directories. The detector cache covers the 60 wide-view clips. The extra FAH passes cover the calibration sets and 15 studio windows.

```bash
source activate.sh
./cache_events.sh
./nv_run.sh observed_boxes.py
./fah_run.sh view_ensemble.py
python fit_studio.py
```

The checkpoint digest applies to the original artifact. A refit may change its serialized bytes. Use a separate directory to run the following commands after a refit.

```bash
python benchmark_v3.py --out runs/v3_refit
python validate_v3.py runs/v3_refit
python report_v3.py runs/v3_refit --output runs/v3_refit
```

EHLE provides one test set. The tracker was frozen before scoring FenHands. No EHLE labels were used for training or tuning. The [session sampler](extra_tracking.py) used reviewed condition metadata and excluded previously used sessions. The official scoring configuration uses the left view, the whole clip and a fixed operating point of 0.05. The new Ropedia clips each contain 151 frames and 101 reviewed frames. The official evaluator handles its native-to-review coordinate mapping. The two adapter files preserve native output coordinates.
