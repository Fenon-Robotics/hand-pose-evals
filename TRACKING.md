# Bidirectional tracking v2

[Measured results](TRACKING_RESULTS.md) · [Previous ensemble](FUSION.md) · [Training code](rig_refine.py) · [Tracker](tracking_v2.py) · [Benchmark runner](benchmark_v2.py) · [Published values and local measurements in CSV](HART21_REFERENCE.csv)

This experimental offline model uses [ViDiHand2](https://fenon-robotics.github.io/ViDiHand-fenon/), [EgoHand-v1](https://huggingface.co/nvidia/EgoHand-v1) and [FAH-H](https://github.com/noahcao/FAH). It requires one short, rectified color video, constant intrinsics and a frame timeline. No reference joints, hand boxes, dataset labels or ground-truth tracks enter inference. The environments and learned checkpoints are installed locally. The pretrained image networks remain frozen.

## Run on this host

Use an unused output path. Example with the supplied 37-frame camera-only smoke test in the workspace.

```bash
cd /home/ubuntu/fenon-handpose/humyn
name=assemble_disassemble_furniture_bench_lamp__20
./infer_v2.sh "vidi/egodex_trial/data/$name.mp4" "runs/$name.camera.npz" runs/example_bidirectional.npz --forward-depth
```

I recommend `./infer_v2.sh input.mp4 camera.npz output.npz --forward-depth` for a new independent test. Omit the flag for the original v2. The optional `--depth-guard` uses a blend fitted to the training windows. The [depth comparison](TRACKING_RESULTS.md#recommended-experimental-setting) is exploratory. The camera file contains K, size, frame_ids and fps as described in [the camera guide](FUSION.md#run-the-installed-model). All backbones run serially under the shared GPU lock. Input clips and reverse RGB buffers must fit in RAM. Processing uses future frames, can be slower than v1, and has no live throughput guarantee.

Load the NPZ with `numpy.load`. Always check `valid` before reading a hand. `xyz` contains 21 joints in camera metres per frame and side. Slot 0 is left and slot 1 is right. Joint 0 is the wrist, followed by four joints per finger from thumb to little finger. `xy` and `box` are projected pixels and a tight xyxy box. `surface_box` includes finger and wrist width. `score` is a ranking signal. Additional flags indicate forward/backward agreement (`backward_used`), extra reverse detections (`added`) and left/right permutations applied to either pass (`switched` and `reverse_switched`). On the external route `metric_scale` records the first scale prior. The new correction can further change metric size.

## Changes since v1

1. [Reverse-time inference](reverse_pass.py) mirrors the RGB sequence, reflects the principal point about the image center, reverses the timeline, and maps the outputs back into the original 3D camera frame and hand order. The same ViDiHand2 instance runs both directions on wide views.
2. A two-state dynamic program penalizes discontinuous palm motion, identity swaps and disagreement between passes. It restarts after gaps. Confidence-weighted averaging requires spatial agreement. An extra reverse detection also needs nearby temporal support and independent detector agreement. The logic can repair a synthetic short swap, but it did not trigger a side permutation on the 20 EHLE sessions. These sessions cannot establish how often real identity swaps are repaired.
3. For cameras away from the learned wide-angle centers, reliable FAH image evidence can adjust the projected joints. The tracker uses the predicted depth to return these changes to metric coordinates. Motion and image coverage influence the ranking. An additional box encloses projected finger and palm volumes and the transverse wrist. The EHLE scoring threshold remains 0.05. A separate ablation retains the previous 15% margin.
4. The narrow-view route retains the previous FAH detector and applies a new [external-camera model](rig_refine.py) within the previous scale prior's optical range. It learns ray offsets, log-depth corrections and a linear joint remapping shared across x, y and z. Training used 36 GigaHands subjects, including 24 added for this run. Thirty contributed 911 usable observations. Leave-one-subject-out errors selected gains of 1.0, 1.0 and 0.75 respectively. The correction can transfer poorly to different rigs with similar intrinsics. The ten new test subjects and original demo subjects are excluded from training.
5. [A separate depth experiment](depth_vote.py) tested whether disagreement between models could predict residual depth on EgoDex. It increased error on held-out training tasks, so its weights are disabled.
6. [Depth adjustment](depth_guard.py) rescales each jointly detected hand by up to 8% along the viewing ray. It leaves image coordinates unchanged and skips recovered hands, narrow views and cameras with less than 0.95 affinity to a calibrated center. The forward-depth variant targets the mean v1 depth of the 19 evaluated joints. The learned blend chooses a fraction of v2 depth from five candidates per camera center using training clips with cross-fitted backbone corrections. The objective minimizes mean error capped at 100 mm, with constraints on PCK20 and per-clip regressions. The two centers retained 0% and 75% of the v2 depth change, using 20 and three windows respectively. The three-window estimate transferred poorly.

No EHLE annotations were used for fitting. The eight extra clips were selected by reviewed condition and session before scoring. The earlier pilot had already informed the choice of problems to address. The new high-motion EgoDex windows were chosen by reference wrist movement for both models, independently of prediction quality.

## Verify or reproduce

On this machine, `./rerun_v2.sh` checks the digests and tests, scores EHLE, recomputes the pooled 3D metrics, reconstructs every final prediction from cached backbone outputs, checks split boundaries and rebuilds the report. It reuses per-window summary files only when the evaluated code and weight hashes match. [Replay](replay_depth.py) also checks both depth variants and compares their outputs with any saved example runs. To verify the forward-depth example above, use `runs/forward_depth_example.npz` as the example output in a fresh workspace. `python verify_v2.py --example FILE` checks an example without a depth flag. Use a new output location for a new model.

To reconstruct the caches in a new workspace on this host, first complete the [v1 setup, training and pilot runs](FUSION.md#reproduce-the-training-and-experiments). The commands below assume that the original, fresh, challenge and panel caches and their baseline results are present. They download additional public data and run new GPU passes. The extra calibration job uses the GigaHands index prepared for v1.

```bash
source activate.sh
python holdout.py
./fusion_cache.sh data/holdout runs/holdout
python motion_check.py
../gpu.sh python motion_check.py prepare
./fusion_cache.sh data/motion runs/motion --frames 41
python extra_giga.py
./fah_run.sh extra_giga.py extract
python rig_refine.py
./fusion_cache.sh data/studio runs/studio
for group in holdout motion studio; do
    python evaluate_fusion.py "runs/$group" "runs/$group/fusion" --scale external_scale.npz
done
../gpu.sh python reverse_pass.py pilot fresh challenge panel holdout motion
./rerun_v2.sh
```

To refit the optional depth blend, use the v1 training folds and run the following from the activated environment in a separate training workspace. The supplied checkpoints already include this step.

```bash
../gpu.sh python reverse_train.py
python depth_guard.py folds
python depth_guard.py
```

On the ten narrow-view studio clips, v2 skips the reverse pass. Derived checkpoints and caches are local research artifacts. Use original weights when verifying the recorded runs. A refit or different floating-point runtime may change a digest.

## Run a paired evaluation on supplied clips

Create a new `data/paired` directory using the [prepared video and reference format](README.md#fresh-prepared-data-and-paired-hart-21-outputs). The generic loader accepts all seven dataset names. Use an unused group name and output directory.

```bash
source activate.sh
./fusion_cache.sh data/paired runs/paired
../gpu.sh python reverse_pass.py paired
python evaluate_fusion.py runs/paired runs/paired/v2 --v2 \
  --hart21 /path/to/paired_exports --slices /path/to/slices.json
```

This command scores original v2. For the recommended variant, also generate v1 predictions for each clip and run `python guarded_eval.py --forward-depth --clip v1.npz v2.npz output.npz` on each pair before scoring the adjusted files. The last two options are independent. Omit either if unavailable. The [export and slice format](FUSION.md#evaluate-on-matched-inputs) includes a decoded video hash and camera timeline. In v2 summaries, `previous` means v1 three-model fusion and `fusion` means v2. EHLE's official metrics require its own reference files and scorer. Generic NPZ wrist matching cannot substitute for EHLE's side-independent box matching.

## Data and licensing limits

[Lightwheel EgoStandard](https://huggingface.co/datasets/LightwheelAI/EgoStandard) and [Ego-Exo4D](https://docs.ego-exo4d-data.org/getting-started/) require approved provider access. No authorized data or credentials for them were present. The [FAH weight license](https://huggingface.co/noahcao/FAH) limits use to research and non-commercial purposes. Built with DINOv3. The port uses the local [reconstructed configuration](fah_config.yaml) and FP16 runtime. Upstream numerical parity and pretraining exclusions are unverified. Separate terms apply to each backbone, MANO, downloaded data and the [EHLE release](https://huggingface.co/datasets/ropedia-ai/EHLE). Refer to [v1 setup notes](FUSION.md#use-restrictions) before reuse.
