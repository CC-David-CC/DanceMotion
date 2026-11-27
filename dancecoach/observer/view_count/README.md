# Four-camera training comparison

This experiment uses the fitted MuJoCo right raise in two Blender rooms. Seed 261125202 provides the entire training set. Seed 261126402 provides the held-out performance. Both use the same MotionGPT prompt, controller and camera layouts. All frames from both rooms of a performance share one split. Each branch trains for 600 Adam updates of 32 RGB exposures using the same sampled room and time indices, initial network weights and optimizer settings.

## Inference

Use Python with PyTorch and NumPy. The bundled model files are in `weights/`. Generate the saved reference predictions with the following command from this directory.

```sh
python fit.py predict held-out-rgb.npz weights
```

The input contract is uint8 RGB, resized from the full 384 × 288 camera image to 64 × 48 with Pillow BOX filtering. The NPZ contains `rgb[room,tick,camera,height,width,channel]`, `layout` (the first three sizes), and the source-group hash. The hash checks split identity. Only RGB enters the network. The checkpoint supplies output normalization, training view names and source-group provenance. Each prediction file contains 22 rig landmark slots, each with camera-space x/z, y/z and depth in metres. The reference output files are `weights/predicted-camera-{2,4}.npy`.

## Evaluation

`score.py` uses supplied camera calibration to combine the recovered rays and depth estimates. It scores every single camera, every pair, and all four together. It also measures a constant train-pose estimate and a reference that assumes the entire phrase duration is known and replays the training trajectory at equal fractional time. Means pool both rooms and all timestamps. The raised-wrist metric selects times when the realized right wrist is above the realized right shoulder. Inference is framewise. The depth prior and fusion weights are fixed. The test uses clean synchronized frames.

`pack.py` reads a verified capture. On the project machines `evaluate.sh` packs a held-out performance, sends only its RGB bundle and layout metadata to the predictor on llm-60, retrieves the predictions, and computes errors locally. To reproduce training, run `python fit.py fit train.npz weights` in a separate working copy. Training requires PyTorch and NumPy. Packing also requires Pillow.

## Per-view exposure control

The paired schedule uses the same random room, time and familiar-camera selections as the original two-view training run. Each familiar batch is followed by the same instants from the side and rear cameras. Run `fit.py fit-paired train.npz paired/weights` to train that four-view branch. The two-view repeat control instead repeats each original batch for its second update. Run `fit.py fit-repeat train.npz repeated/weights` for this control. Both longer runs use 1,200 updates and 38,400 image exposures. The four-view branch sees more distinct camera images per pair of updates. Results for every subset are in `paired/scores.json` and `repeated/scores.json`. The same second-seed take serves as a development benchmark throughout.

## Left/right motion and camera-path transfer

Run `compare_raises.sh` for the mixed-arm training and test on the independent left and right takes. The mixed four-view checkpoint uses one generated take of each side at 1,200 updates. Both takes have 350 training timestamps per room. The evaluation clips have 170 left-raise and 290 right-raise timestamps. The predictor emits every landmark from each RGB view. The prompt side selects only the wrist scored by the evaluator.

`prompt_studio.py --eight` adds a low dolly, high tripod pan, handheld-style path and wide orbit to the four-view capture. The extended left-raise evaluation is stored in `dancecoach/dataset/prompt-studio/left-test-461/eight/`. Run `evaluate_paths.sh` to freeze predictions and score all eight singles, 28 pairs, 70 quartets and the full rig. The replay shows per-view RGB predictions and their single-camera 3D errors. Run `check_path_agreement.py CAPTURE both-raises/eight` to test majority agreement and write its frozen estimates and scores.

## Image-plane heatmap experiment

`heatmap.py train WEIGHTS TRAIN_NPZ LEFT_TRAIN_NPZ --mirror` fits a 22-landmark heatmap detector on CUDA at 64 × 48, with 1,200 batches of 32 and training-only image translations, scaling, rotation and anatomical reflection. Omit `--mirror` to reproduce the plain heatmap variant. `heatmap.py infer WEIGHTS RGB_NPZ PIXELS_NPY` consumes the same RGB-only bundle as the original regressor and writes 22 projected landmarks in original 384 × 288 raster coordinates. The saved weights are in `heatmap/model.pt` and `mirrored-heatmap/model.pt`. Both train on the original four views of the two training raises. All four additional camera paths remain evaluation-only. The fusion comparison in `score_heatmap.py` preserves the mixed model's metric depth prediction for each landmark and substitutes the heatmap's calibrated ray. Single-view depth therefore still requires that earlier model. The paired and eight-view results pool two familiar rooms.

## Training on moving cameras

The camera-path experiment keeps the mirrored detector architecture, optimizer, seed, two training motions, 1,200 updates and batch size of 32. Each training room adds four traveling cameras with different starting azimuths, heights and focal lengths. Their paths sweep in opposite directions between rooms. Use `prompt_studio.py --training-orbits` to create this rig. The existing captures in `raise-right-fit/training-orbits` and `left-train-203/training-orbits` reuse those performances' saved geometry.

Run `train_camera_paths.sh` after packing both rigs. It checks each physical timeline before joining camera images, trains on llm-60, saves RGB-only inference for two disjoint evaluation motions, and runs the original separate geometry and agreement evaluations. These evaluation trajectories have been used in previous development iterations. Run `score_two_camera_geometry.py OUTPUT CAPTURE.npz SIDE` to triangulate every camera pair using only the two predicted image points and supplied calibration. The raw stereo report counts positive-depth estimates and reports how many fit the two images and also fall within 5 cm of simulator truth.

## Standing depth

The standing-floor experiment keeps every image ray from the orbit-trained heatmap and substitutes the optical depth. Run `standing_depth.py` for the vertical body-plane approximation. It intersects predicted ankle rays with the training rig's median ankle height above the calibrated floor, then intersects joint rays with a vertical plane at that range. It falls back to the previous depth when the construction is unusable.

`project_depth.py train MODEL TRAIN1 TRAIN2` trains a separate geometry model using the world-space training trajectories, randomized pinhole projections, localization noise and occasional left/right slot swaps. It uses normalized image rays, optical-centre height above the floor and the world vertical expressed in camera coordinates. Run `project_depth.py infer MODEL INPUT OUTPUT` on a camera-only archive with the heatmap rays, calibration and excluded evaluation group ID. The saved checkpoint and both inference fixtures are in `projected-depth/`. Run `compare_depth.py` to score all subsets. Both evaluations use the same synthetic rig stature and calibrated floor. The comparison has no real-phone accuracy claim.

## Asynchronous camera inputs

`asynchronous_stereo.py` simulates per-exposure arrival delays and independently loses 2% of camera frames in delayed runs. At each 50 Hz readout it takes each camera's latest arrived exposure and its calibration at exposure time. The jitter schedule gives camera A 0–4 frames of delay and B 1–4 frames. Each report also includes fixed B delays of 1–4 and a clean control. A scalar velocity gain is fitted using the two training takes and three camera pair layouts to approximate the synchronized estimator output. Only previously arrived stereo pairs supply the velocity history. The archived readouts contain source indices, arrivals and estimated world positions, including startup coverage.

Run with `--depth-prior` for the 0.05 along-ray weight and the frozen randomized-projection depth model. Training inputs for this variant are produced by running the heatmap's `training-features` mode followed by `training_wrist_depth.py` on the two orbit-training packs. Evaluation retains the original heatmap and depth checkpoints and their disjoint input-group checks.
