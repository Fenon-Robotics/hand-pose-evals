# FenHands layer analysis

[Inspect a failure](https://fenon-robotics.github.io/hand-pose-evals/analysis/index.html#753bc114/89) · [Read the report](https://fenon-robotics.github.io/hand-pose-evals/analysis/report.html) · [Measurements](../../docs/analysis)

Open the inspector from GitHub Pages or open the checked-out HTML locally with the traces directory alongside it. A GPU and weights are unnecessary for viewing. Use the arrow keys to step through scored source frames. Numbers are zero-based within each recording and gaps in the original sampling remain. Each clip loads on demand.

The frozen candidate supplies all activations. The original supplies comparison flags. The study includes windows with a flag on either checkpoint and their comparison frames. A clear frame can contain unmeasured errors. The two checkpoints each use a single network, independently of one another.

## Reading the evidence

- The frame ledger and coverage manifest identify every clip and frame. A missing pose read indicates that no crop ran on that path. The original benchmark thresholds differ from the frame review flags.
- D00–D22 are detector stages. The dense input path uses D00–D18. S00–S31 are the active pose encoder blocks. T00–T03 mark the causal video transformer. A camera crop can be a repeated or rejected read. Its call order does not identify a final hand.
- Each tile contains 36 pooled activation magnitudes. For spatial features, the cells pool squared response across channels and spatial bins before taking the square root. Other tensors use 36 bins in feature order. Each map uses its own maximum. A bright feature alone cannot identify a faulty layer.
- The compressed activation table records the frame mean over reads for each layer. The deviation uses each clip’s median and 1.4826 times its median absolute deviation. Flat or rarely observed layers have no deviation score. The reference includes future frames.
- Each trace wraps a JSON object in a call to loadTrace. Within each series, ranges give the starting read and number of reads per reviewed frame. Decode the base64 payload in read-major, layer-minor order. Each 48-byte entry contains three little-endian float32 values for RMS, peak and grid maximum followed by 36 unsigned bytes scaled to that maximum.
- The intervention tables measure controlled changes to the frozen computation. The no-change control uses block index −1. The label-assisted crop and skeleton substitutions are diagnostics only. The study does not cover every internal operator and does not prove that a particular layer caused an error.

## Checking the export

From the repository root, run `python3 tools/analysis/check.py` to verify all traces, frame identifiers, flags, checksums, checkpoint identities and measurement counts. Run `python3 tools/study/build.py` to rebuild the evaluation page. The published data already include the inspector, visualizations and PDF.

The export tool accepts the original offline analysis directory and the EHLE clips metadata. It removes imagery and reference coordinates from the restricted sources, checks images embedded in the report against the approved example recordings and rebuilds the public manifest. To regenerate the illustrated preview and PDF after export, use `python3 tools/analysis/render.py` with Playwright and Chromium installed. These publication scripts do not train or rescore the model.

## Sources

The research previews and annotations are adapted from [Ropedia EHLE](https://huggingface.co/datasets/ropedia-ai/EHLE), [GigaHands by Fu et al.](https://huggingface.co/datasets/freddie007/GigaHands) and [InterHand2.6M by Moon et al.](https://github.com/facebookresearch/InterHand2.6M) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Fenon resized the previews and added overlays. These sources provide 229 preview windows. The other 83 windows show predictions and activation measurements without source images or reference coordinates from Xperience-10M, EgoDex or HOT3D. Full recordings are not included. See the [weight terms](../../docs/weights/WEIGHTS_LICENSE.txt) for the separate noncommercial research conditions on FenHands and its dependencies.
