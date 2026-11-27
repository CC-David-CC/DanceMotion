# Planted motion RGB benchmark

Use the ten train groups and six evaluation groups recorded in the planted-capture dataset index. The two direct regressors share a CNN architecture, initialization seed, 600 Adam updates, and 32 exposures per update. The two-view branch trains on Fixed and Moving; the four-view branch also sees Side and RearDiagonal. The heatmap detector trains separately on all ten original four-view training packs for 1,200 updates. It supplies image-plane detections and reuses the four-view direct regressor's single-view depth. Its training budget differs from the direct-regression comparison.

From this directory on a workstation with the source capture packs, run:

```sh
python prepare.py
python ../fit.py fit train.npz weights
```

From the project root, train the image-plane detector with a CUDA-enabled PyTorch installation:

```sh
p=dancecoach/observer/view_count/planted-baseline
mapfile -t packs < "$p/train-files.txt"
python dancecoach/observer/view_count/heatmap.py train "$p/weights/heatmap.pt" "${packs[@]}"
```

For held-out prediction on llm-60, stage the two inference scripts, weights, and RGB-only archives using the same directory layout. Run `bash freeze.sh` and `bash freeze_heatmaps.sh` from the experiment directory. These use the installed MotionGPT Python environment and bubblewrap. The predictor sees one 64×48 RGB archive and checkpoint files. The sandbox excludes source annotations, other performances and network access. Predict each camera independently. Supply recorded extrinsics and intrinsics to the fusion stage after freezing the predictions.

Return the frozen outputs and their checksum lists to the workstation with the reference data. Run `python evaluate.py` and `python evaluate.py --heatmap`. Direct outputs encode normalized camera x/z, y/z and metric z; heatmap outputs are in original 384×288 raster coordinates. Fusion uses the calibrated viewing rays and a weak depth prior. The results include every single camera, all six camera pairs, and four views together. Errors use metres internally and centimetres in reports. Summary means weight each held-out performance and each same-size camera subset equally. Wrist p95 summaries average the per-cell percentiles.

Run `python replay_wrist.py` for the reserved right-wave overlay. The packed images are magnified for inspection. Cyan rings mark projected MuJoCo right wrists and yellow crosses mark the detector predictions.
