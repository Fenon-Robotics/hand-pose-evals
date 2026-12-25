# Three-model pilot results

**No verified HART-21 wins.** These measurements cover 45 clips or windows and 3,400 frames from five public sources. The [Humyn benchmark](https://humynlabs.ai/humyn-hart-21) uses 3,148 selected clips and 28 slices. Its exact windows, scorer and paired predictions were unavailable. EgoStandard and Ego-Exo4D remain untested. [Run the model](FUSION.md) · [Published targets](published.json)

## 3D performance

Fusion combines ViDiHand2, EgoHand-v1 and FAH-H. MPJPE measures camera-space joint error in millimetres, PA measures error after similarity alignment. Both use matched hands only. Recall and PCK count misses. Jitter is mean second difference in mm per frame squared on matched triples. It includes real movement.

| Window | Clips | Matched / eligible | Recall | MPJPE ↓ | PA ↓ | AP50 | PCK2D | PCK20 | Jitter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pilot EgoDex | 10 | 1321 / 1321 | 100.00% | 18.21 | 5.32 | 0.966 | 69.42% | 68.54% | 1.41 |
| Pilot GigaHands | 5 | 677 / 807 | 83.89% | 61.74 | 7.80 | 0.492 | 30.97% | 11.68% | 20.46 |
| Pilot HOT3D | 6 | 772 / 772 | 100.00% | 12.37 | 4.50 | 0.998 | 93.49% | 83.79% | 1.40 |
| Pilot InterHand2.6M | 3 | 254 / 254 | 100.00% | 31.93 | 6.76 | 0.803 | 89.64% | 40.74% | 3.86 |
| New EgoDex | 6 | 382 / 383 | 99.74% | 23.18 | 5.44 | 0.963 | 65.22% | 50.47% | 2.05 |
| New HOT3D | 3 | 164 / 164 | 100.00% | 14.74 | 4.34 | 1.000 | 93.55% | 79.72% | 1.79 |

The original EgoDex, HOT3D and InterHand2.6M pilot aggregates fall beyond the favorable end of the six published frozen-pipeline ranges. Those are different samples with approximate scoring. On new HOT3D recordings, 14.74 mm is inside the published 14–21 mm range. GigaHands misses the published 6.3 mm shape error, 0.65 AP50 and 43% 2D PCK. InterHand AP50 trails Humyn’s separate alternative-detector result of 0.93.

## What changed on the same videos

Errors below are in millimetres. Previous combines calibrated ViDiHand2 and EgoHand. FAH-H is the locally calibrated single model without the external scale prior. The first three error columns use each method’s own matches. The last two restrict both methods to the identical set of reference hands.

| Window | Previous | FAH-H | Fusion | Previous recall | Shared hands | Previous shared | Fusion shared |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pilot EgoDex | 28.81 | 18.45 | 18.21 | 100.00% | 1321 | 28.81 | 18.21 |
| Pilot GigaHands | 85.66 | 201.68 | 61.74 | 3.10% | 23 | 85.38 | 80.83 |
| Pilot HOT3D | 15.01 | 14.28 | 12.37 | 100.00% | 772 | 15.01 | 12.37 |
| Pilot InterHand2.6M | 90.26 | 32.07 | 31.93 | 51.18% | 130 | 90.26 | 32.04 |
| New EgoDex | 41.87 | 23.40 | 23.18 | 99.74% | 382 | 41.87 | 23.18 |
| New HOT3D | 21.74 | 11.70 | 14.74 | 100.00% | 164 | 21.74 | 14.74 |

The largest gains on the new egocentric clips come from adding FAH-H. It alone does better on new HOT3D, with higher jitter than fusion. The new HOT3D set includes one window with no eligible hands. Only two recordings contribute 3D error. The new EgoDex sample has six different tasks. The model weights stayed fixed across both groups.

A paired clip bootstrap with 10,000 resamples estimates changes from the previous model. Negative MPJPE and positive PCK changes favor fusion. Small cohorts and related recordings make uncertainty estimates exploratory. An interval is omitted when a resample has no eligible matches.

| Window | MPJPE change [95%] | PCK20 change in points [95%] | Lower MPJPE / comparable clips |
| --- | ---: | ---: | ---: |
| Pilot EgoDex | -10.61 [-17.80, -3.51] | +26.43 [+8.82, +41.97] | 7 / 10 |
| Pilot GigaHands | -23.92 | +11.60 [+2.64, +21.29] | 1 / 1 |
| Pilot HOT3D | -2.64 [-5.35, +0.14] | +3.96 [-0.94, +9.45] | 5 / 6 |
| Pilot InterHand2.6M | -58.33 | +40.26 [+10.20, +78.79] | 2 / 2 |
| New EgoDex | -18.69 [-35.09, -2.32] | +12.66 [-3.24, +33.48] | 5 / 6 |
| New HOT3D | -7.00 | +24.87 | 2 / 2 |

## External depth check

The first GigaHands run exposed a depth bias (201.86 mm). The follow-up fit used 12 separate subjects, nine with enough matches. Multiplying XYZ by 1.316 near that camera calibration cut pilot error to 61.74 mm. The correction leaves projection and aligned shape error unchanged and increases jitter. It can mis-scale another camera with similar optics.

On a separate 120-frame FAH-H component check across six more subjects, mean error changed from 223.58 to 57.78 mm and PCK20 from 0.00% to 10.11%. Five subjects had matches and improved. The sixth had zero detections, giving 189 matches across 230 reference hands. These extra subjects are excluded from the 45-clip total.

## EHLE left view

The three models ran on 12 complete clips from distinct Xperience-10M sessions. Four were sampled by the proposed condition and eight by confirmed labels. One proposed crossing lacked a confirmed crossing. The official [EHLE evaluator](https://github.com/Ropedia/EHLE) uses the confirmed groups below, which can overlap. Keypoint recall uses reviewed annotations at 0.1 and AP50 uses wearer boxes. The released ViDiHand2 predictions use the upstream pipeline. Previous and fusion were run locally.

| Group | Model | Clips | Wearer recall | Precision | AP50 | Keypoint recall | Side error ↓ | Flips / 100 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | Released ViDiHand2 | 12 | 86.91% | 82.15% | 0.827 | 42.09% | 1.36% | 2.14 |
| all | Previous | 12 | 89.92% | 85.11% | 0.871 | 42.59% | 1.57% | 2.07 |
| all | Fusion | 12 | 90.30% | 85.39% | 0.882 | 44.32% | 1.51% | 1.74 |
| crossing | Released ViDiHand2 | 3 | 94.39% | 95.97% | 0.913 | 39.41% | 1.22% | 2.47 |
| crossing | Previous | 3 | 94.06% | 96.28% | 0.913 | 39.22% | 1.05% | 2.13 |
| crossing | Fusion | 3 | 95.05% | 96.97% | 0.926 | 40.00% | 1.04% | 2.11 |
| hand_overlap | Released ViDiHand2 | 5 | 92.21% | 90.99% | 0.871 | 48.10% | 2.45% | 3.71 |
| hand_overlap | Previous | 5 | 94.67% | 93.42% | 0.929 | 48.80% | 3.03% | 3.83 |
| hand_overlap | Fusion | 5 | 94.56% | 93.32% | 0.931 | 51.12% | 2.93% | 3.18 |
| bystander | Released ViDiHand2 | 5 | 84.73% | 71.85% | 0.778 | 33.50% | 0.66% | 0.67 |
| bystander | Previous | 5 | 87.96% | 74.50% | 0.850 | 35.39% | 0.80% | 0.65 |
| bystander | Fusion | 5 | 88.38% | 74.85% | 0.860 | 37.36% | 0.79% | 0.65 |
| fast_motion | Released ViDiHand2 | 2 | 100.00% | 63.61% | 0.998 | 52.65% | 0.00% | 0.00 |
| fast_motion | Previous | 2 | 100.00% | 63.61% | 1.000 | 53.73% | 0.00% | 0.00 |
| fast_motion | Fusion | 2 | 100.00% | 63.61% | 1.000 | 53.55% | 0.00% | 0.00 |

Fusion increased overall wearer recall and keypoint recall over both baselines. It made more side errors than released ViDiHand2. Side flips remain a priority. The crossing and overlap groups show 2.11 and 3.18 flips per 100 pairs respectively, compared with Humyn’s published 0.26 and 0.32 on its own selection. On the two fast-motion clips, precision was only 63.61% for all three methods.

For the local post-event diagnostic a wearer track must be annotated during the event and have three consecutive annotated frames after it. Success requires IoU ≥ 0.5 and the correct side for three consecutive frames. Delay measures the start of that run from the first eligible post-event triplet. A continuously correct track gets zero delay. This measures continuity and recovery together. It cannot establish identity through an unobserved gap.

| Cohort | Model | Tracks | Successful | Within 250 ms | Correct post-event hand frames |
| --- | ---: | ---: | ---: | ---: | ---: |
| challenge | previous | 7 | 7 | 6 | 261 / 318 |
| challenge | fusion | 7 | 7 | 6 | 261 / 318 |
| panel | previous | 15 | 15 | 15 | 686 / 705 |
| panel | fusion | 15 | 15 | 15 | 690 / 705 |

## Runtime on the Quadro RTX 6000

The per-clip timers across 1,212 EHLE frames totaled 57.6 s for ViDiHand2, 68.1 s for EgoHand and 175.0 s for FAH-H. Their sum gives approximately 4.0 frames/s of serial model processing. These timers exclude model loading, queue time, some decoding and final fusion. End-to-end throughput will be lower. The 20 FPS source clips were processed offline.

## Evidence limits

- The original pilot uses up to 81 frames per clip. New windows use 41. Some test subjects may recur across recordings. Test hashes are distinct from calibration inputs. Upstream pretraining overlap remains unknown.
- HOT3D references are fitted MANO joints. Humyn uses native landmarks for the main benchmark. Its separate 3.979 mm result uses a different 98-clip protocol. The EgoDex clips do not reproduce the curated difficult subset.
- GigaHands has large reprojection discrepancies on several hands. Calibration on the same camera family limits the generality of this improvement. The external branch was developed after seeing pilot failures.
- [Scoring details](README.md#fresh-prepared-data-and-paired-hart-21-outputs) include wrist matching and projection conventions. The official EHLE tables use a different matching rule. Track IDs follow anatomical slots. The new model has no independently trained wearer classifier.
