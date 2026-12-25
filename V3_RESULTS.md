# Crossings, occlusion and external-camera pose

**78 windows, 5,603 decoded frames, five datasets.** v3 improved GigaHands position accuracy and reduced some hand-overlap flips. Crossings did not improve. On the eight additional EHLE sessions, both recall and side stability were worse. Keep v2 forward depth as the reference for general tracking.

[Reproduce the experiment](FENHANDS.md) · [56 target rows in CSV](HART21_V3.csv) · [HART-21 results](https://humynlabs.ai/humyn-hart-21)

These are local comparisons with the previous ensemble. Humyn’s 3,148 clips, 28 slices, ground truth, scoring configuration and paired outputs were unavailable. The local samples and the 3D diagnostic differ from Humyn’s protocol. No head-to-head win is established. EgoStandard and Ego-Exo4D still require provider access.

## What changed on real video

Arrows run from v2 with forward depth to v3 on identical frames. The official EHLE evaluator reviews 101 frames per clip in the left view. The 28 sessions include 20 earlier sessions and eight additional ones. Each row covers full clips, and conditions may overlap. Lower side error and flips are better. Higher recall and AP are better. A dash indicates no eligible measurement.

| EHLE | Clips | Recall | Partly hidden recall | AP50 | Keypoint recall | Side error | Flips / 100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 28 | 88.73% → 87.63% | 88.06% → 86.66% | 85.65% → 83.63% | 52.95% → 52.89% | 2.31% → 2.12% | 1.89 → 1.69 |
| Earlier | 20 | 87.69% → 86.36% | 83.71% → 82.33% | 82.01% → 80.82% | 42.36% → 42.28% | 1.33% → 0.86% | 1.85 → 1.38 |
| New | 8 | 90.68% → 90.02% | 97.12% → 95.68% | 89.61% → 89.22% | 73.71% → 73.71% | 4.07% → 4.37% | 1.96 → 2.25 |
| Crossing | 10 | 85.17% → 84.86% | 81.89% → 82.03% | 82.57% → 80.27% | 49.58% → 49.51% | 3.18% → 3.19% | 1.18 → 1.19 |
| Overlap | 11 | 94.87% → 92.61% | 97.09% → 93.71% | 91.85% → 90.17% | 67.49% → 67.47% | 4.58% → 4.24% | 3.56 → 3.20 |
| Hand and object | 2 | 97.77% → 96.53% | 96.44% → 94.47% | 96.35% → 94.72% | 71.12% → 71.12% | 4.05% → 5.13% | 6.14 → 7.25 |
| Gloves | 1 | 100.00% → 100.00% | – → – | 100.00% → 100.00% | – → – | 0.00% → 0.00% | 0.00 → 0.00 |
| Bystander | 9 | 81.41% → 80.19% | 78.54% → 71.71% | 79.60% → 77.23% | 62.05% → 62.02% | 3.90% → 4.13% | 0.59 → 0.60 |

At the same score threshold of 0.05, v3 changed the box extent for 4,102 hand observations. The association solver reassigned 0 frames and filled 0 gaps. The differences in side metrics came from which detections the evaluator matched. The model has yet to demonstrate a real swap repair in these sessions.

Pooled flip rate changed by -0.20 per 100 pairs. A paired bootstrap over sessions gave a 95% interval of [-0.77, +0.26] with 10,000 draws. The interval includes zero. Humyn reports 0.26 for crossings and 0.32 for overlap.

### Did misses hide flips?

The official metric compares consecutive matched observations and can span a gap. A second check counts adjacent reviewed frames of the same reference track only when both versions matched both endpoints. It keeps the denominator identical across versions.

| Condition | v2 flips / pairs | v3 flips / pairs | Common pairs | v2 flips | v3 flips |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 78 / 4133 | 69 / 4080 | 3930 | 69 | 62 |
| Crossing | 19 / 1607 | 19 / 1601 | 1539 | 17 | 17 |
| Overlap | 72 / 2020 | 63 / 1970 | 1876 | 64 | 57 |
| Hand and object | 24 / 391 | 28 / 386 | 377 | 24 | 28 |

Post-event success requires three consecutive correct-side visible matches. Delay is measured to the start of the first successful triplet.

| Version | Eligible tracks | Recovered | Within 250 ms | Correct hand frames | Visible hand frames |
| --- | ---: | ---: | ---: | ---: | ---: |
| v2 | 49 | 48 | 45 | 1770 | 1954 |
| v3 | 49 | 48 | 44 | 1745 | 1954 |

## GigaHands and the other 3D datasets

Position error (MPJPE) and shape error after similarity alignment (PA-MPJPE) use 19 joints on matched hands. PCK includes misses. AP50 uses tight projected boxes with pooled ranking. Jitter measures second differences in mm per frame squared and includes real motion.

| Dataset | Recall | Position mm | Shape mm | AP50 | 2D PCK | PCK20 | Jitter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GigaHands | 85.20% → 85.37% | 66.42 → 63.95 | 7.33 → 7.25 | 59.91% → 60.14% | 46.11% → 46.25% | 12.89% → 14.69% | 12.49 → 11.04 |
| pilot/GigaHands | 83.89% → 84.14% | 58.46 → 55.76 | 7.30 → 7.22 | 50.64% → 51.93% | 40.23% → 39.76% | 12.86% → 13.93% | 15.44 → 13.50 |
| studio/GigaHands | 87.92% → 87.92% | 82.17 → 80.22 | 7.37 → 7.31 | 77.01% → 76.56% | 58.31% → 59.71% | 12.96% → 16.26% | 5.98 → 5.58 |
| HOT3D | 100.00% → 100.00% | 13.19 → 13.19 | 4.54 → 4.54 | 100.00% → 100.00% | 93.09% → 93.09% | 80.89% → 80.89% | 1.79 → 1.79 |
| EgoDex | 99.95% → 99.95% | 19.78 → 19.78 | 5.49 → 5.49 | 95.64% → 95.60% | 64.27% → 64.27% | 62.16% → 62.16% | 1.59 → 1.59 |
| InterHand2.6M | 100.00% → 100.00% | 31.67 → 31.67 | 6.56 → 6.56 | 80.80% → 80.80% | 91.13% → 91.13% | 41.15% → 41.15% | 3.04 → 3.04 |

The GigaHands row combines five demo windows and ten subject-disjoint studio windows. Both versions matched the same 1,019 hands. Position error fell in 12 of 15 windows. The paired window bootstrap interval for the change was [-4.10, -0.99] mm. Some windows share subjects, so this interval can understate uncertainty. Camera calibration used separate subjects from the same rig family. Humyn flags errors in the GigaHands reference labels.

**The GigaHands targets still missed are 6.3 mm shape error and 65% AP50.** An exploratory image-margin ranking reached 65.67% AP50 on the 15 windows after inspection. It hurt precision on both calibration checks and is disabled. The checks below use a standalone FAH-H branch without cross-model fallback.

| Confidence ranking | v3 AP50 | Image-margin AP50 |
| --- | ---: | ---: |
| 36 calibration subjects | 66.08% | 63.77% |
| Six other subjects | 73.65% | 71.34% |

HOT3D references here are fitted landmarks. Humyn uses native landmarks in its main table. Our separate local 21-joint diagnostic measured 4.521 mm against a published 3.979 mm under a different FAH evaluation. InterHand2.6M includes only three local windows. Its AP50 trails Humyn’s alternate 93% detector result.

## Controlled tracking failures

In 27 eligible EgoDex and HOT3D clips, each test took a three-frame interval around the closest predicted palms with both tracks available. Swapping both outputs for that interval produced 81 repaired frames out of 81, with 0 additional switches. Erasing each primary hand separately led to 162 reconstructions out of 162. Of 2,907 eligible reconstructed joints, 60.75% were within 20 mm of the reference.

These tests corrupted the fused pose after inference. Both auxiliary networks and both detector views retained their observations. Real occlusion can hide a hand from every model at once.

Reconstruction verified the prior 70-window baseline. Independent full GPU inference checks completed for 2 clips. The CSV provides the published values and local measurements for each available target.
