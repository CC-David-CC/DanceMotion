# Single-person development detector

Use `heatmap.pt` with the repository's `dancecoach/observer/view_count/heatmap.py`. The detector takes one 64×48 RGB observation at a time, with channel values divided by 255. Its local heatmap centroid gives 22 landmark slots. The inference command reports them in native 384×288 edge-origin pixel coordinates. The weights contain the source groups, random seed, batch size and optimization steps. [Training and evaluation](../development_baseline.py) · [Training sources and pack hashes](train-sources.json).

From the capture checkout on llm-60, run the example on CPU or add `--device cuda`.

```bash
~/dancecoach-motion/legacy/bin/python dancecoach/dataset/coverage-v1/development-baseline/infer_sample.py /tmp/pose-pixels.npy
```

The example includes four synchronized RGB views from one development tick. On llm-60 the CPU and GPU four-image runs differed by at most 0.007 native pixels. Evaluating the same images within the original larger GPU batch shifted one joint's peak estimate by up to 1.83 native pixels. The sample checker compares equivalent batch sizes.

The earlier detector, the release detector and a first-surface-masked loss run were scored on the same development images. The latter uses only joints with clear rays or a first hit on the subject for training. See [2D errors](score.json) and [calibrated triangulation errors](stereo-scores.json). The stereo report covers both wrists, all six camera pairs and the full four-view rig. The fraction within 5 cm includes failed triangulations in its denominator. The 3D comparison uses no depth prediction or body-shape prior. This detector has single-person synthetic development evidence.
