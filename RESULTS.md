# Hand pose research results

**No paired HART-21 result is available.** Humyn’s [published ranges](https://humynlabs.ai/humyn-hart-21) cover different slices. Its exact clips, native labels, scoring configuration and predictions were unavailable.

The calibration model used 3,157 matched hands from 23 training clips. The evaluation below uses 24 separate clips and at most 81 consecutive frames each. All 3D rows compare the same decoded frames and calibration with and without the new model. The local baseline is the FP16 ViDiHand2 port.

On EgoDex, camera-space error improved on 10 of 10 windows. Overall it changed from 81.80 to 30.39 mm. External-camera performance and coworker identity remain unresolved.

## Camera-space results

Lower errors are better. PCK20 counts missing hands as failures. MPJPE and PA-MPJPE exclude misses. Reported jitter measures the second difference of matched joints, in mm/frame².

| Source | Method | Matched / eligible | Recall % | MPJPE mm | PA-MPJPE mm | PCK20 % | 2D PCK % | Box AP50 | Jitter |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HOT3D | baseline | 772 / 772 | 100.00 | 15.05 | 4.98 | 79.62 | 92.49 | 0.995 | 1.36 |
| HOT3D | candidate | 772 / 772 | 100.00 | 15.06 | 4.98 | 79.61 | 92.38 | 0.995 | 1.27 |
| EgoDex | baseline | 1321 / 1321 | 100.00 | 81.80 | 9.20 | 0.13 | 52.52 | 0.237 | 1.19 |
| EgoDex | candidate | 1321 / 1321 | 100.00 | 30.39 | 5.96 | 35.31 | 59.06 | 0.944 | 1.01 |
| InterHand2.6M | baseline | 130 / 254 | 51.18 | 90.25 | 12.51 | 0.46 | 34.75 | 0.318 | 0.97 |
| InterHand2.6M | candidate | 130 / 254 | 51.18 | 90.26 | 12.51 | 0.48 | 34.73 | 0.318 | 0.77 |
| GigaHands | baseline | 25 / 807 | 3.10 | 85.67 | 10.00 | 0.08 | 0.22 | 0.108 | 1.84 |
| GigaHands | candidate | 25 / 807 | 3.10 | 85.66 | 9.97 | 0.08 | 0.22 | 0.106 | 1.59 |

### Published HART-21 targets on different samples

These are the [reported ranges](published.json) for the frozen system. They cannot be used to rank the models on this pilot. EHLE uses 2D keypoint recall. HOT3D excludes the separate FAH experiment.

| Source | Clips | Recall % | MPJPE mm | PA-MPJPE mm | AP50 | 2D % | PCK20 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| HOT3D | 257 | 84–89 | 14–21 | 7.5–8.7 | 0.84–0.94 | 74–83 | 53–74 |
| EgoStandard | 404 | 99.8–100 | 24–33 | 7.2–7.9 | 0.99–1 | 86–89 | 31–51 |
| EgoDex | 468 | 88–96 | 26–32 | 8.5–9.3 | 0.44–0.74 | 29–56 | 25–38 |
| Ego-Exo4D | 397 | 58–85 | 30–44 | 9.2–14.3 | 0.49–0.92 | 22–41 | 10–22 |
| EHLE | 957 | 71–88 | — | — | 0.62–0.84 | 19–55 | — |
| InterHand2.6M | 578 | 20 | 46 | 9.7 | 0.4 | 17 | 6 |
| GigaHands | 87 | 79 | 127 | 6.3 | 0.65 | 43 | 0.3 |

### Coverage and interpretation

- HOT3D used 6 clips and 410 frames. The fallback supplied 0 additional hand predictions.
- EgoDex used 10 clips and 761 frames. The fallback supplied 0 additional hand predictions.
- InterHand2.6M used 3 clips and 243 frames. The fallback supplied 0 additional hand predictions.
- GigaHands used 5 clips and 405 frames. The fallback supplied 0 additional hand predictions.

EgoDex references are headset estimates. Better agreement may reflect calibration or annotation conventions. HOT3D uses fitted MANO joints from EgoHandBench. Humyn scores native landmarks in its main comparison. InterHand2.6M uses external views and fully annotated hands. GigaHands has a major reference discrepancy. The median reprojection gap between triangulated points and supplied 2D estimates varies from 7 to 767 pixels by clip and side. Treat it as an alignment investigation. Sample sizes are too small for a generalization claim.

EgoStandard and Ego-Exo4D were unavailable. The full candidate has no official EHLE result. Neither a measured HART-21 comparison nor a seven-dataset win can be inferred from this pilot.

### External camera failure analysis

On the two-hand InterHand2.6M sequence, the frozen system missed every eligible hand under the side-and-wrist rule. After seeing this failure I tested the [supplemental detector alone](runs/narrow/summary.json) on the same three sequences. It reached 95.67% recall but produced 159.83 mm MPJPE and 39.98 mm/frame² jitter. I kept this exploratory version out of the model.

## Separate EHLE tracking experiment

Replayed the released ViDiHand2 predictions on the official left-view benchmark, full clip, IoU 0.5, reviewed keypoints. No fitting on these clips. The experiment added two-sided gap repair and confidence reranking to the released predictions only. It was rejected after AP50 regressed and identity outcomes stayed unchanged.

| Condition | Wearer recall % | AP50 % | Side error % | Flips / 100 | Keypoint recall at 0.1 % |
|---|---:|---:|---:|---:|---:|
| all | 88.17 → 88.18 | 84.32 → 81.29 | 0.31 → 0.31 | 0.18 → 0.18 | 31.66 → 31.66 |
| bystander | 79.54 → 79.54 | 73.31 → 70.28 | 0.63 → 0.63 | 0.20 → 0.20 | 27.35 → 27.35 |
| crossing | 90.67 → 90.67 | 87.23 → 84.26 | 0.61 → 0.61 | 0.40 → 0.40 | 40.24 → 40.25 |
| hand overlap | 90.26 → 90.26 | 86.26 → 84.67 | 1.56 → 1.57 | 1.08 → 1.08 | 39.42 → 39.42 |
| hand object | 88.77 → 88.77 | 83.51 → 80.03 | 0.07 → 0.07 | 0.06 → 0.06 | 32.66 → 32.66 |
| frame boundary | 87.95 → 87.95 | 82.59 → 78.48 | 0.22 → 0.22 | 0.09 → 0.09 | 28.86 → 28.87 |
| gloves | 75.58 → 75.58 | 71.03 → 67.53 | 0.06 → 0.06 | 0.06 → 0.06 | 28.34 → 28.34 |
| low quality | 91.83 → 91.83 | 89.10 → 86.72 | 0.01 → 0.01 | 0.01 → 0.01 | 26.66 → 26.67 |
| no hands | 72.47 → 72.50 | 64.03 → 52.17 | 0.08 → 0.08 | 0.00 → 0.00 | 13.40 → 13.40 |

Each cell goes from released ViDiHand2 to experimental recovery. The no-hands condition uses full clips, including frames outside the empty window.

Across 3,600 clips and 1,078 sessions, both runs covered 363,600 reviewed frames. The separate Fenon overlap test found 86 events across 29 sessions. Both runs kept 58, switched to a coworker 22 times and lost 6. No individual outcome changed. In the fastest bin, over three box diagonals per second, recall changed from 81.35% to 81.34%.

## Runtime and verification

On the Quadro RTX 6000 the standalone run logged 81 frames, 162 hands, 6.04s decode through save, 13.41 FPS, 11.53 GB peak allocated. Model loading was excluded. This was the InterHand2.6M two-hand failure at 334 × 512. The timing cannot establish sustained throughput at acceptable quality.

[Standalone run](runs/infer.log) · [Checks](runs/verification.log) · [Unit tests](runs/tests.log)

## Evidence

[Reproduction and assumptions](README.md) · [3D clip results](runs/comparison/summary.json) · [EHLE baseline](runs/baseline_ehle.json) · [EHLE recovery](runs/candidate_ehle.json) · [Events](runs/events.json) · [Reprojection audit](runs/giga_reprojection_px.json)

Residual checkpoint SHA-256 `0e1003e21bc2c6f8b7df0430881d9502f839531338be6cb840734d98059ad854`
