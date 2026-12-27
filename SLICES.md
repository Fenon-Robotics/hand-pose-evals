# Supplemental FenHands evaluation

[Live comparison](https://fenon-robotics.github.io/hand-pose-evals/#shape) · [Slice results](archive/supplemental.csv) · [Individual windows](archive/slice-windows.csv) · [Published reference](https://humynlabs.ai/humyn-hart-21)

The four supplemental measurements use the frozen [FenHands inference policy](fenhands.py). We selected 133 windows before inference, with 4,133 distinct video frames across views. They are separate from the original 78-window run and the two additional EgoDex probes. Each row estimates performance on a local sample. Humyn's exact clip lists and paired predictions were unavailable.

## What was measured

| Group | Source | Windows | Frames scored |
|---|---|---:|---:|
| HOT3D hard cases | Aria RGB, one window for each of six local difficulty criteria and one easier control | 7 | 287 |
| HOT3D Quest 3 | Left monochrome camera, central window | 6 | 246 |
| InterHand2.6M, 10 camera minutes | First 20 views from the hour sample | 20 | 600 |
| InterHand2.6M, 60 camera minutes | All views, including the 10-minute subset | 120 | 3,600 |

### HOT3D

[HOT3D-Clips](https://huggingface.co/datasets/bop-benchmark/hot3d) provides camera calibration, hand shape and hand poses in its labeled training split. We used that split for local diagnostics. The public challenge test archives omit the hand poses needed for this scoring method. These are in-sample diagnostics with respect to the dataset split. Upstream training overlap is possible.

We projected UmeTrack's native landmarks into each camera using the [Hand Tracking Toolkit](https://github.com/facebookresearch/hand_tracking_toolkit). We rotated the fisheye image and the 3D coordinates clockwise and rectified each frame to a fixed 480 × 480 pinhole camera. We retained hands with positive depth and at least 10 of 20 native landmarks in frame. The wrist supports matching. The wrist and a duplicate placeholder for the missing thumb base are excluded from joint scoring. The 19 remaining joints are native finger landmarks. The original 12-window Aria row uses separate recordings and fitted MANO landmarks.

[The selection code](tools/hot3d_slices.py) lists the source archive numbers. Each Quest 3 window uses frames 54 through 94 inclusive. For the hard sample we ranked every 41-frame window of seven Aria clips using image and annotation data. We used wrist displacement for motion, low Laplacian variance for blur, low mean intensity for darkness, low modeled hand visibility for occlusion, proximity to the image boundary for edge cuts, and palm orientation relative to the camera ray for oblique angles. The control favors low average difficulty ranks. A maximum-weight assignment uses each criterion and each participant once. These are relative rankings within a small pool. Room uniqueness and equivalence to Humyn's hard set are unverified.

### InterHand2.6M

We used the [30 fps test image release](https://mks0601.github.io/InterHand2.6M/) with test camera calibration and world-coordinate joint annotations. The [sampler](tools/interhand_views.py) reads 12 fixed archive parts. Per part it takes the first 10 qualifying camera views in archive order, checking that every source frame in each 900-frame interval exists. We interleave the parts before taking the 20-view subset. The 120 views include repeated actions recorded from several angles. One camera hour here means an hour of accumulated viewpoints.

We sampled the middle frame of every second, with source offsets 15, 45, …, 885. We ran inference at 1 Hz and reset the tracker between views. This reduces temporal information and cannot establish performance at 30 fps. Each hand requires all 21 joints to be labeled, positive depth, and at least 11 projected joints inside the image. The local hour estimate uses 71 cameras across 10 capture and sequence combinations. The 10-minute estimate shares observations with it and should never be counted again when pooling frames.

## Scoring

The [scorer](score.py) checks hand side and uses a wrist-distance threshold of 0.8 times the larger projected hand extent. Shape error (PA-MPJPE) removes translation, rotation and scale and averages over 19 joints per matched hand. The pooled error weights each window by its matched-hand count. Misses count against recall and PCK. A window with no matches contributes zero matches to the pooled denominator and has no shape estimate. Read the error alongside the coverage of eligible hands. Box AP50 uses a pooled confidence ranking and tight projected boxes.

## Reproduce the results

Use the [configured research environment](FENHANDS.md) and separately obtained weights. From the project root, make the toolkit importable for data preparation. Only aggregate scores, counts and window IDs are included with this report.

```bash
source activate.sh
git clone https://github.com/facebookresearch/hand_tracking_toolkit.git data/hand_tracking_toolkit
git -C data/hand_tracking_toolkit checkout a22c3a1e4561b3c15ad097fe97611f96025081a0
PYTHONPATH="$PWD/data/hand_tracking_toolkit:$PYTHONPATH" python tools/hot3d_slices.py
python tools/interhand_views.py
bash tools/run_extra_slices.sh hot
bash tools/run_extra_slices.sh inter
python tools/build_evals.py
python -m unittest discover -s tools
```

The GPU jobs reuse cached predictions under `runs/extra_slices`. Keep the window selections and checkpoints fixed when resuming. The video and camera pass through the same components used by the single-clip command. References are stored separately from network outputs. The scorer checks pairing and rejects duplicate decoded video hashes and hashes found in the local fusion and studio training manifests.

## Remaining access

- **EgoStandard** covers five unmeasured rows. Request access on [Lightwheel’s Hugging Face dataset page](https://huggingface.co/datasets/LightwheelAI/EgoStandard), describing the intended evaluation and public reporting of aggregate results. Once approved, authenticate locally with `hf auth login` and use the dataset bucket for the needed head-camera videos, calibration, task labels and 3D hand trajectories.
- **Ego-Exo4D** covers four unmeasured rows. Sign in to [Lab22](https://www.lab22.ai/ego4d), select Ego-Exo4D, and have the appropriate person review and execute the agreement. Follow the [official download instructions](https://docs.ego-exo4d-data.org/getting-started/) to configure the issued credentials locally. Use [EgoPose hand annotations](https://docs.ego-exo4d-data.org/annotations/ego_pose/) with the matching videos and camera parameters. The [downloader](https://docs.ego-exo4d-data.org/download/) accepts a dedicated profile and can filter by take ID. Start with metadata and hand annotations to identify relevant takes before downloading video.

After approval, verify the listing and fetch the hand annotation subset with the provider CLIs. Replace the example AWS profile name with the local one.

```bash
hf buckets list LightwheelAI/EgoStandard -h
egoexo -o data/egoexo --s3_profile egoexo --parts metadata
egoexo -o data/egoexo --s3_profile egoexo --parts annotations --benchmarks handpose
```

Keep access tokens and AWS credentials outside this repository and chat. Data access alone does not supply Humyn’s selected evaluation windows.
