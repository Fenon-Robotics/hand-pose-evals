# Hand tracking v2 results

**70 local windows and 4,695 frames across five datasets.** The previous three-model ensemble and v2 were scored on the same decoded frames. [Implementation and reproduction](TRACKING.md) · [Published targets and local values](HART21_REFERENCE.csv)

**No verified HART-21 wins.** [Humyn](https://humynlabs.ai/humyn-hart-21) evaluates 3,148 clips across 28 slices. We lack the selected windows, native labels, official scoring configuration and paired HART-21 predictions. EgoStandard and Ego-Exo4D were unavailable. No local value below certifies a win.

## Recommended experimental setting

Use `--forward-depth` for the next independent evaluation. On calibrated wide views it keeps the forward depth estimate while retaining the new projected pose. All runs below use identical windows. The depth variants were developed after inspecting the HOT3D regression. These are exploratory results on reused data.

| Source | v1 mm | v2 mm | Learned blend mm | Forward depth mm | v1 PCK20 | Forward depth PCK20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EgoDex | 19.80 | 19.78 | 19.78 | 19.78 | 62.10% | 62.16% |
| GigaHands | 71.22 | 66.42 | 66.42 | 66.42 | 10.75% | 12.89% |
| InterHand2.6M | 31.93 | 31.67 | 31.67 | 31.67 | 40.74% | 41.15% |
| HOT3D | 13.38 | 14.42 | 14.00 | 13.19 | 80.75% | 80.89% |
| pilot/HOT3D | 12.37 | 13.38 | 12.96 | 12.08 | 83.79% | 84.16% |
| fresh/HOT3D | 14.74 | 13.08 | 13.38 | 14.62 | 79.72% | 79.43% |
| motion/HOT3D | 16.52 | 20.11 | 19.02 | 16.67 | 68.65% | 68.19% |

Lower camera-space error in millimetres is better. PCK20 is the share of joints within 20 mm. The last three rows break down the pooled HOT3D row. On the three new HOT3D windows, the forward-depth option still trails v1. Only the EgoDex clips in the motion group were selected for high wrist motion. Both depth options preserve the v2 image coordinates, validity and boxes. All EHLE outputs used for scoring are unchanged.

## Reading the original v2 results

The sections below and the chart compare the previous ensemble with the original v2 before depth adjustments. Higher recall, AP50 and PCK are better. Lower errors and fewer side flips are better. Camera-space error (MPJPE) and aligned shape error (PA-MPJPE) use 19 joints on matched hands. Misses count against recall and PCK. The 3D diagnostic computes AP from tight projected boxes. EHLE uses its own official evaluator.

## 3D results pooled across windows

Each row pools all eligible hand observations and recomputes AP across predictions. The number of clips varies across tasks and capture systems.

| Source | Windows | Recall | MPJPE mm | PA mm | Box AP50 | 2D PCK | PCK20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EgoDex | 20 | 99.95% → 99.95% | 19.80 → 19.78 | 5.50 → 5.49 | 94.67% → 95.64% | 64.21% → 64.27% | 62.10% → 62.16% |
| GigaHands | 15 | 85.20% → 85.20% | 71.22 → 66.42 | 7.81 → 7.33 | 58.53% → 59.91% | 35.76% → 46.11% | 10.75% → 12.89% |
| HOT3D | 12 | 100.00% → 100.00% | 13.38 → 14.42 | 4.58 → 4.54 | 99.80% → 100.00% | 92.89% → 93.09% | 80.75% → 76.55% |
| InterHand2.6M | 3 | 100.00% → 100.00% | 31.93 → 31.67 | 6.76 → 6.56 | 80.34% → 80.80% | 89.64% → 91.13% | 40.74% → 41.15% |

### Changes on exactly the same hands

These MPJPE comparisons restrict both methods to the same matched reference hands. Jitter uses matched equally spaced triples for each method, in millimetres per frame squared. It includes actual movement.

| Dataset | Matched / eligible in v2 | Common hands | Common MPJPE mm | Jitter | Box matches in v2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| EgoDex | 1990 / 1991 | 1990 | 19.80 → 19.78 | 1.59 → 1.59 | 1924 |
| GigaHands | 1019 / 1196 | 1019 | 71.22 → 66.42 | 16.99 → 12.49 | 814 |
| HOT3D | 1116 / 1116 | 1116 | 13.38 → 14.42 | 1.86 → 1.72 | 1116 |
| InterHand2.6M | 254 / 254 | 254 | 31.93 → 31.67 | 3.86 → 3.04 | 254 |

### New windows collected for this run

The four EgoDex test tasks use 41-frame windows chosen for large in-view wrist movement before inference. Three HOT3D windows are non-overlapping segments from previously represented recordings. Ten new GigaHands subjects each contribute 20 frames. They share camera hardware with calibration subjects.

| Source | Windows | Recall | MPJPE mm | PA mm | Box AP50 | 2D PCK | PCK20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EgoDex | 4 | 100.00% → 100.00% | 22.62 → 22.57 | 6.37 → 6.35 | 84.49% → 87.81% | 38.88% → 39.17% | 47.99% → 48.23% |
| HOT3D | 3 | 100.00% → 100.00% | 16.52 → 20.11 | 5.10 → 5.23 | 99.90% → 100.00% | 89.71% → 89.36% | 68.65% → 56.32% |
| GigaHands | 10 | 87.92% → 87.92% | 89.96 → 82.17 | 7.83 → 7.37 | 76.03% → 77.01% | 45.69% → 58.31% | 8.82% → 12.96% |

### Earlier windows rerun

The pilot uses up to 81 frames per clip. The earlier follow-up uses up to 41. One HOT3D follow-up window has no eligible hands. Position error worsened on the six original HOT3D windows and improved on the three earlier follow-up windows.

| Source | Windows | Recall | MPJPE mm | PA mm | Box AP50 | 2D PCK | PCK20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pilot EgoDex | 10 | 100.00% → 100.00% | 18.21 → 18.20 | 5.32 → 5.32 | 96.59% → 96.84% | 69.42% → 69.40% | 68.54% → 68.56% |
| Pilot GigaHands | 5 | 83.89% → 83.89% | 61.74 → 58.46 | 7.80 → 7.30 | 49.19% → 50.64% | 30.97% → 40.23% | 11.68% → 12.86% |
| Pilot HOT3D | 6 | 100.00% → 100.00% | 12.37 → 13.38 | 4.50 → 4.48 | 99.77% → 100.00% | 93.49% → 93.78% | 83.79% → 79.87% |
| Pilot InterHand2.6M | 3 | 100.00% → 100.00% | 31.93 → 31.67 | 6.76 → 6.56 | 80.34% → 80.80% | 89.64% → 91.13% | 40.74% → 41.15% |
| Follow-up EgoDex | 6 | 99.74% → 99.74% | 23.18 → 23.17 | 5.44 → 5.44 | 96.32% → 98.13% | 65.22% → 65.38% | 50.47% → 50.54% |
| Follow-up HOT3D | 3 | 100.00% → 100.00% | 14.74 → 13.08 | 4.34 → 4.08 | 100.00% → 100.00% | 93.55% → 93.93% | 79.72% → 83.12% |

### Separate 21-joint shape check

On the available HOT3D windows, FAH's side-independent IoU matcher at 0.3 and 21-joint shape metric gave 4.564 → 4.521 mm (1116 matched of 1116 eligible in v2). This local diagnostic uses tight projected joint boxes and our available fitted MANO references. It does not replicate the 98-clip FAH harness behind Humyn’s 3.979 mm. The full upstream loader requires both MANO templates. Only the licensed right template was installed here.

## EHLE tracking

All 20 clips use different Xperience-10M sessions. The 12 earlier sessions are reported separately from eight new sessions selected before scoring. The [EHLE evaluator](https://github.com/Ropedia/EHLE) ran on all 101 reviewed frames per left video, using the released reference labels, IoU ≥ 0.5 and a 0.05 score threshold. Reviewed condition groups can overlap. These small samples have substantial uncertainty.

![Paired session changes in keypoint recall, side error and flip rates](TRACKING_RESULTS.png)

| Full clips | N | Wearer recall | AP50 | Keypoint recall | Side error | Flips / 100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 20 | 85.35% → 87.69% | 81.88% → 82.01% | 35.31% → 42.36% | 2.43% → 1.33% | 2.40 → 1.85 |
| Original | 12 | 90.30% → 90.86% | 88.17% → 86.86% | 44.32% → 51.78% | 1.51% → 0.98% | 1.74 → 1.68 |
| Holdout | 8 | 74.45% → 80.69% | 67.60% → 71.31% | 22.21% → 28.67% | 4.88% → 2.19% | 4.17 → 2.27 |
| Crossing | 5 | 78.51% → 84.00% | 72.08% → 78.37% | 24.22% → 29.64% | 0.87% → 0.95% | 1.78 → 1.95 |
| Hand overlap | 7 | 92.95% → 96.06% | 90.39% → 90.53% | 47.90% → 57.26% | 5.06% → 2.60% | 4.81 → 3.45 |
| Bystander | 6 | 87.12% → 83.68% | 85.28% → 79.25% | 38.92% → 45.76% | 0.70% → 0.29% | 0.57 → 0.30 |
| Fast motion | 3 | 93.48% → 93.84% | 93.69% → 93.48% | 52.01% → 54.02% | 0.00% → 0.00% | 0.00 → 0.00 |

The main improvement is keypoint recall. Crossing clips still have more side flips in v2, and bystander clips have lower wearer recall. Across the 99 frames in the single labeled no-hands window, neither version made a false detection. This is too little evidence to establish performance on empty scenes. Gloves were not sampled as a dedicated condition.

### What changed in the boxes

The middle row holds box padding at 15% while changing pose and tracking. The last row uses projected finger, palm and wrist extents. These variants use the same threshold and scorer.

| Version | Recall | AP50 | Keypoint recall | Side error | Flips / 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous | 85.35% | 81.88% | 35.31% | 2.43% | 2.40 |
| v2 with prior padding | 86.16% | 79.96% | 42.26% | 1.77% | 2.30 |
| v2 with hand contours | 87.69% | 82.01% | 42.36% | 1.33% | 1.85 |

### Paired uncertainty and recovery

Changes are v2 minus the previous prediction, in percentage points except flips per 100 matched observation pairs. Brackets give the central 95% interval across 10,000 paired session bootstrap resamples. Event windows are the shorter annotated periods inside each clip. These intervals describe sampling variability only.

| Sample | Wearer recall | Keypoint recall | Side error | Flips / 100 |
| --- | ---: | ---: | ---: | ---: |
| 20 full clips | +2.33 [-0.71, +5.85] | +7.06 [+5.05, +9.52] | -1.10 [-2.35, -0.17] | -0.55 [-1.46, +0.06] |
| 8 new clips | +6.23 [+1.05, +13.04] | +6.46 [+5.04, +9.91] | -2.69 [-6.08, +0.00] | -1.91 [-4.71, +0.00] |
| 20 events | +1.36 [-1.10, +6.19] | +6.23 [+2.05, +12.00] | -2.09 [-6.80, +0.00] | -0.68 [-3.92, +1.70] |
| 8 new events | +3.33 [+0.00, +21.05] | +6.16 [+0.00, +13.87] | -1.26 [-10.84, +0.00] | +1.22 [+0.00, +8.93] |

The post-event diagnostic requires a wearer track present during the event with three consecutive annotated frames afterward. Success requires three consecutive correct-side, matched boxes. Delay starts at the first eligible triplet and ends at the start of the first successful triplet. Continuously correct tracks get zero delay.

| Version | Eligible tracks | Successful | Within 250 ms | Correct post-event hand frames |
| --- | ---: | ---: | ---: | ---: |
| v1 | 32 | 30 | 29 | 1139 / 1283 |
| v2 | 32 | 31 | 30 | 1177 / 1283 |

## Remaining gaps against published targets

These values are orientation points on different footage. Slice ranges are not confidence intervals. No count of metrics won is inferred from them.

| Measure | Local v2 | HART-21 publication |
| --- | ---: | ---: |
| Crossing flips / 100 | 1.95 | 0.26 |
| Overlap flips / 100 | 3.45 | 0.32 |
| GigaHands shape error | 7.33 mm | 6.3 mm |
| GigaHands AP50 | 59.91% | 65% |
| GigaHands 2D PCK | 46.11% | 43% |
| InterHand2.6M AP50 | 80.80% | 40% frozen, 93% alternate |
| EHLE keypoint recall | 42.36% | 19–55% |

HOT3D references here use MANO fits. Humyn’s main comparison uses native landmarks. GigaHands includes disputed labels and large reprojection discrepancies. Our camera correction uses separate training subjects from the same camera family, whereas Humyn reports one frozen pipeline without dataset-specific tuning. Public backbone training overlap cannot be excluded.
