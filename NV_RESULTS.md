# Which model to use

**Use the combined model for offline EgoDex-style pose accuracy. Keep calibrated ViDiHand2 for smoother tracks.** NVIDIA EgoHand-v1 with RT-DETR is the option with a public implementation and OpenMDW 1.1 weights that runs without ViDiHand2 or MANO. It performed worse on both egocentric 3D pilots. [Setup and commands](NVIDIA.md) · [NVIDIA model card](https://huggingface.co/nvidia/EgoHand-v1) · [Fenon implementation](https://fenon-robotics.github.io/ViDiHand-fenon/)

**A win over [HART-21](https://humynlabs.ai/humyn-hart-21) remains unverified.** The published [seven-dataset targets](RESULTS.md#published-hart-21-targets-on-different-samples) span 3,148 clips in 28 slices. The exact manifest, corresponding HART-21 predictions and official scoring code were unavailable. EgoStandard and Ego-Exo4D were unavailable locally. The external-camera results are too weak to support deployment across all seven datasets.

## What changed

- On EgoDex the blend reduced MPJPE from 30.39 to 28.81 mm and increased PCK20 by 6.80 percentage points. Error fell in 7 of 10 clips. The paired change was −1.58 mm with a 95% clip bootstrap interval of −5.19 to +1.85 mm. Box AP50 fell from 94.45% to 91.95% and jitter rose from 1.01 to 1.63 mm/frame².
- On HOT3D the blend improved 5 of 6 clips. The mean change of −0.06 mm was small, with a 95% interval of −0.11 to +0.02 mm. Both intervals include zero. The bootstrap resampled whole clips 10,000 times, preserving model pairing. Windows may be correlated.
- EgoHand calibration helped EgoDex but increased HOT3D error from 30.12 to 52.77 mm. Only three HOT3D training windows were available. For standalone NVIDIA inference on similar HOT3D footage, omit the residual checkpoint.
- On the two external datasets, EgoHand found more hands but had larger errors among matches. The blend leaves predictions unchanged for these unfamiliar camera intrinsics. GigaHands has unresolved [reprojection discrepancies](runs/giga_reprojection_px.json), so its absolute errors are especially uncertain.

## Paired local 3D pilot

All systems used identical decoded RGB windows, timestamps and calibration, verified by frame hashes and metadata. The held-out set comprised 1,819 frames across 24 windows, up to 81 consecutive frames each. No reference boxes were used. The two residuals used the same 23 training clips. ViDiHand2 contributed 3,157 training hands and EgoHand 3,013. One training clip had zero same-side eligible EgoHand observations. It remained in the training manifest and contributed no fit rows. The learned EgoHand weights for translation and articulation were 40% and 40% for the EgoDex camera and 0% and 10% for HOT3D, before attenuation. They were selected from training clips only.

MPJPE and PA-MPJPE average 19 joints over matched hands. PCK includes misses. A lower matched error can reflect easier matches, so compare recall alongside it. Jitter is a second difference in mm/frame². See [matching rules](README.md#fresh-prepared-data-and-paired-hart-21-outputs). EgoDex references are headset estimates. HOT3D uses fitted MANO references, whereas Humyn's main result uses native landmarks. A holdout from this calibration experiment may overlap upstream pretraining.

| Dataset | Model | Matched / eligible | Recall % | MPJPE mm | PA-MPJPE mm | PCK20 % | 2D PCK % | AP50 % | Jitter |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| EgoDex | EgoHand | 1239 / 1321 | 93.79 | 61.05 | 7.91 | 6.89 | 54.75 | 72.68 | 3.47 |
| EgoDex | EgoHand calibrated | 1239 / 1321 | 93.79 | 34.85 | 6.40 | 29.93 | 52.52 | 84.54 | 2.71 |
| EgoDex | ViDiHand2 calibrated | 1321 / 1321 | 100.00 | 30.39 | 5.96 | 35.31 | 59.06 | 94.45 | 1.01 |
| EgoDex | Blend | 1321 / 1321 | 100.00 | 28.81 | 5.53 | 42.11 | 60.31 | 91.95 | 1.63 |
| HOT3D | EgoHand | 771 / 772 | 99.87 | 30.12 | 8.15 | 36.69 | 83.63 | 94.84 | 4.04 |
| HOT3D | EgoHand calibrated | 771 / 772 | 99.87 | 52.77 | 7.32 | 6.23 | 67.38 | 90.06 | 3.80 |
| HOT3D | ViDiHand2 calibrated | 772 / 772 | 100.00 | 15.06 | 4.98 | 79.61 | 92.38 | 99.51 | 1.27 |
| HOT3D | Blend | 772 / 772 | 100.00 | 15.01 | 4.90 | 79.83 | 92.62 | 99.64 | 1.30 |
| InterHand2.6M | EgoHand | 161 / 254 | 63.39 | 140.21 | 7.69 | 5.12 | 44.38 | 63.55 | 5.35 |
| InterHand2.6M | EgoHand calibrated | 161 / 254 | 63.39 | 140.20 | 7.69 | 5.14 | 44.47 | 63.37 | 4.79 |
| InterHand2.6M | ViDiHand2 calibrated | 130 / 254 | 51.18 | 90.26 | 12.51 | 0.48 | 34.73 | 31.82 | 0.77 |
| InterHand2.6M | Blend | 130 / 254 | 51.18 | 90.26 | 12.51 | 0.48 | 34.73 | 31.82 | 0.77 |
| GigaHands | EgoHand | 140 / 807 | 17.35 | 184.65 | 12.45 | 0.00 | 0.89 | 9.50 | 21.02 |
| GigaHands | EgoHand calibrated | 140 / 807 | 17.35 | 184.63 | 12.44 | 0.00 | 0.87 | 9.66 | 20.49 |
| GigaHands | ViDiHand2 calibrated | 25 / 807 | 3.10 | 85.66 | 9.97 | 0.08 | 0.22 | 10.64 | 1.59 |
| GigaHands | Blend | 25 / 807 | 3.10 | 85.66 | 9.97 | 0.08 | 0.22 | 10.64 | 1.59 |

## Official EHLE replay and overlap events

The [official evaluator](https://github.com/Ropedia/EHLE) scored released predictions on all 3,600 left-view clips and 363,600 frames. These numbers apply to those published systems only. Humyn sampled 957 clips. The local blend has no full EHLE score. EgoHand's release omits ranking scores, so its official AP is unavailable.

| Release | Recall % | Precision % | Keypoint recall % | Side error % | Flips / 100 | Fast recall % | Kept | Taken | Lost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ViDiHand2 | 88.17 | 84.55 | 31.66 | 0.31 | 0.18 | 81.35 | 58 | 22 | 6 |
| EgoHand-v1 + RT-DETR | 77.55 | 59.08 | 20.32 | 8.83 | 1.76 | 62.45 | 35 | 15 | 36 |

Fast recall uses 50,385 hands moving above three box diagonals per second. The last three columns use Fenon's separate event analysis of 86 coworker overlaps across 29 sessions. Each event ends with the wearer retained, the hand taken over by another person, or the track lost. The EgoHand minus ViDiHand2 retention difference has a 95% session bootstrap interval of −39.8 to −10.5 percentage points.

[Calibrated models and blend](runs/blend.json) · [NVIDIA clip scores](runs/nv_comparison/summary.json) · [ViDiHand2 clip scores](runs/comparison/summary.json) · [EgoHand EHLE](runs/nv_ehle.json) · [ViDiHand2 EHLE](runs/baseline_ehle.json) · [Overlap events](runs/nv_events.json) · [Tests](runs/nv_tests.log)

## Implementation checks

All 17 unit tests passed. For two independent command-line runs the masks matched the cached evaluation. The largest per-coordinate difference was 0.179 mm on the 81-frame NVIDIA example and under 0.001 mm on the 37-frame combined example. All 74 hand predictions on that EgoDex example used both models. [Verification log](runs/nv_verification.log) · [Example predictions](runs/combo_example.npz)
