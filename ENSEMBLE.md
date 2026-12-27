# FenHands on the ViDiHand2 study clips

[Watch the ensemble](https://fenon-robotics.github.io/hand-pose-evals/ensemble.html#ensemble) · [Clip manifest](docs/ensemble.csv) · [Original study](https://fenon-robotics.github.io/ViDiHand-fenon/)

The gallery covers all 14 MP4s on the [reference page at the time of the run](https://github.com/Fenon-Robotics/ViDiHand-fenon/tree/704fab05cfce61e197c2bda80b8d027cc96813ee/videos). Each model received clean camera frames. The published MP4s contain another system’s predictions, so we use them only to check alignment and supply the left comparison panel.

| Source | Selection | Inference | Default playback |
|---|---|---|---|
| [EHLE](https://huggingface.co/datasets/ropedia-ai/EHLE) | 4 complete rectified left views, 101 frames each | 20 fps | ½× |
| [EgoHands](https://doi.org/10.1109/ICCV.2015.226) | 8 windows of 150 frames from the [study manifest](https://github.com/Fenon-Robotics/ViDiHand-fenon/blob/bf107e7f0d561c9c215b3281892f8ef44746a111/egodex_trial/results/egohands_clips.json) | 30 fps | ½× |
| [Gen-HumanEgo via EgoHandBench](https://huggingface.co/datasets/WANG-XIXI/EgoHandBench) | 2 central 240-frame windows from the [seeded selection](https://github.com/Fenon-Robotics/ViDiHand-fenon/blob/bf107e7f0d561c9c215b3281892f8ef44746a111/egodex_trial/gen_video.py) | 30 fps | 1× |

## Reading the comparisons

The left panel comes from the reference video. It retains the ViDiHand2 marks, including EHLE’s reference boxes. In the two-panel source movies we drop the HaMeR or earlier ownership-filter panel. The right panel uses FenHands predictions from the same source frames. One H.264 timeline keeps the two panels aligned. Frame buttons count from 1 within the selected clip. The manifest gives inclusive source frame IDs, starting at zero for the two datasets indexed by local frame number. Gen-HumanEgo uses the camera file’s source IDs.

The [FenHands policy](FENHANDS.md) runs ViDiHand2, NVIDIA EgoHand-v1 and FAH-H, then selects a tracking path using camera intrinsics. EHLE and Gen-HumanEgo use the wide-angle path with the mirrored reverse pass and contact tracking. EgoHands uses the standard path under the [trial’s assumed 54° horizontal field of view](https://github.com/Fenon-Robotics/ViDiHand-fenon/blob/bf107e7f0d561c9c215b3281892f8ef44746a111/egodex_trial/egohands_video.py). The sources contribute differently depending on support and calibration. The renderer uses only the final valid 21-joint projections. Predictions can drift, switch sides, bridge gaps, follow another person or fall outside the image. We add no poses during rendering. Display-only mosaics obscure faces in EgoHands.

The clips illustrate model behaviour. The original win, tie and fail filenames describe the selection for the earlier study. They say nothing about whether FenHands was correct. The manifest counts model outputs, including off-screen coordinates. There is no HART-21 video output or new benchmark score here.

## Reproduce

Use the [configured FenHands environments](FENHANDS.md#run-on-this-host) and a fresh run directory. Obtain the continuous EgoHands archive `egohands_videos.zip` from the original release or its [dataset mirror](https://hyper.ai/en/datasets/17249). The labelled still images alone do not cover the required intervals. Keep the archive and raw clips outside the published site.

```bash
source activate.sh
root=runs/vidi_gallery
mkdir -p "$root"/{reference,videos}
page=https://raw.githubusercontent.com/Fenon-Robotics/ViDiHand-fenon/704fab05cfce61e197c2bda80b8d027cc96813ee
trial=https://raw.githubusercontent.com/Fenon-Robotics/ViDiHand-fenon/bf107e7f0d561c9c215b3281892f8ef44746a111/egodex_trial
ehle=https://huggingface.co/datasets/ropedia-ai/EHLE/resolve/dd3e242e74dc3cdc21dc99a4eaf30d104cbbf1ae/clips
gen=https://huggingface.co/datasets/WANG-XIXI/EgoHandBench/resolve/cbc648bd67f01d42867928a511190413472dcb4d/datasets/gen_humanego_1h
curl -fsSL "$trial/results/egohands_clips.json" -o "$root/egohands_clips.json"
for id in 181720d1 9689c787 3f980849 63eb502a; do
  mkdir -p "$root/ehle/$id"
  for file in left.mp4 calib.json; do
    curl -fsSL "$ehle/$id/$file" -o "$root/ehle/$id/$file"
  done
done
for id in 709f72051f954a398fa86cc0d0e3aada_camera3 53215ab72e6f43ecb332cb798a3dfb0e_camera3_qc_cut_001; do
  curl -fsSL "$gen/mp4/rgb_480p/$id.mp4" -o "$root/reference/$id.mp4"
  curl -fsSL "$gen/cameras_json/$id.json" -o "$root/reference/$id.json"
done
for clip in $(tail -n +2 docs/ensemble.csv | cut -d, -f1); do
  curl -fsSL "$page/videos/$clip.mp4" -o "$root/videos/$clip.mp4"
done
python tools/prepare_ensemble.py "$root" --ehle "$root/ehle" --gen --ego-zip /path/to/egohands_videos.zip
bash tools/run_ensemble.sh "$root"
python tools/render_ensemble.py "$root"
python tools/build_evals.py
python -m unittest discover -s tools
```

The batch runner loads each network once per stage and starts each clip with its own camera and source IDs. It checks the decoded RGB digest, camera and timeline before reusing a stage. Recreate the run directory if weights or code change. The renderer checks the source against the published video on every frame, verifies the RGB digest and joint reprojections, and decodes both finished movies to check frame counts and rates. Compressed file digests can vary by encoder build.

For local playback with frame stepping, serve the docs directory with an HTTP server that supports byte ranges. GitHub Pages supports these requests.

## Credits

EHLE footage by Ropedia, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). EgoHands by Sven Bambach, Stefan Lee, David Crandall and Chen Yu, ICCV 2015. Gen-HumanEgo footage by [GenRobot](https://huggingface.co/datasets/genrobot2025/Gen-HumanEgo), with the edited Gen-HumanEgo videos and stills under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Fenon added overlays and paired views. The comparison panels originate in the linked Fenon study using [ViDiHand2](https://github.com/NTUYWANG103/ViDiHand). FAH weights are for noncommercial research only.
