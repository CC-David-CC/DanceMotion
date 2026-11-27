# Two-phone capture pilot

Record the same short phrase on both phones. Start with a stationary front and oblique view that each include the dancer's shoes and raised hands. Use three distinct visible cues in both recordings, one before the phrase, one near the middle and one after. Keep both original recordings. Page 3 can record a silent take and download it on the phone. [Phone recorder](https://arpa.net.ai/dancecoach/3/)

For a first room take, have one consenting dancer stand where both views include the floor and their raised hands. Start both recordings. Use three visible claps, with the first before the motions, the middle between the left and right raises, and the last after the wave. Record the first frame showing palm contact in each view. The claps anchor the clocks and belong outside the action intervals. Allow the dancer to return to rest between the written requests.

| Order | Written request |
|---|---|
| 1 | Stand still with your arms down. |
| 2 | Stand in place. Raise your left hand above your head, then lower it. |
| 3 | Stand in place. Raise your right hand above your head, then lower it. |
| 4 | Stand in place. Open both arms to the sides, then return them to your sides. |
| 5 | Stand in place and wave your right hand twice. |

The script records what was requested. A reviewer labels what the cameras show, including an incomplete action or a side they cannot identify. Keep the original phrase timing for that review.

## Use the laptop workspace

Transfer the two original recordings from the phones to the laptop. On a Linux laptop with `uv`, `ffmpeg` and `ffprobe`, run this from the project root with a new private workspace directory. The command opens a local browser page. Starting the same command again reopens the saved workspace.

```sh
uv run --script dancecoach/dataset/phone-pilot/laptop_intake.py ~/.local/share/dancecoach/room-pilot-001
```

1. Select each camera’s original video. Enter the view descriptions, session ID, dancer aliases and the reference to permission for recording and review. Choose **Prepare cue worksheet**.
2. Mark the three shared cues on each camera, enter the cue reviewer’s alias and choose **Open aligned replay**. Check the middle-cue timing error and the number of paired and primary-only exposures. If the middle cue fails, use **Mark cues on the individual recordings**. It opens both cameras at their previous middle marks. Change the affected mark to the matching visible event. Both timing versions remain available from the workspace home page.
3. Open **Review and label movement intervals**. Mark and keep each observed interval. Choose **Verify and save to workspace** to check the review against both original recordings and store it. **Download review** also gives the reviewer a portable JSON file for later corrections.

The source videos stay in the workspace’s `intake/` directory. Each set of cue marks has its own directory under `alignments/`, with the original-timestamp session record, an offline replay and its verified review versions. A second click with identical marks or an identical review reuses the existing result. Home lists completed alignments after a restart. Stop the local server with Ctrl+C when finished. [Browser exercise with two Page 3 recordings](browser-camera-rehearsal/laptop-intake-verification.json)

## Use the file-based tools

Copy the two media files and the example specification into a private working folder. Record the session ID, dancer aliases, view descriptions and the reference to the permission for that recording. Name the three cues in chronological order. Use the same visible instant in each view, such as the first frame showing the palms in contact. The first and last cues align the clocks. The middle cue checks that alignment independently. Choose the maximum acceptable time difference for the intended analysis. The example uses 12 ms.

From this directory, use Python 3, ffprobe and ffmpeg. Supply a new directory for each output. The two video paths in the specification resolve relative to the specification file.

```sh
python3 frame_review.py /path/to/private/spec.json /path/to/private/worksheet
```

Open the worksheet’s `index.html` in a browser. Seek or step to each cue independently on each camera and select the corresponding cue button. Enter a reviewer alias and save the six marks. The marks identify each original file by its hash and each selected frame by its presentation timestamp. The worksheet and export work offline.

```sh
python3 import_session.py /path/to/private/spec.json /path/to/private/session-001 --marks /path/to/cue-marks.json
python3 frame_review.py /path/to/private/session-001/session.json /path/to/private/review --session
```

Open `review/index.html` to play aligned exposures. Choose “All primary exposures” to include times when only the primary view qualifies. Each view shows seconds since its own first frame. The session timeline follows the primary camera. Review folders contain images of the original take and belong in the same private workspace.

Alternatively, enter the three zero-based presentation frame indices in each camera’s `cue_frames` list and run the importer directly.

```sh
python3 import_session.py /path/to/private/spec.json /path/to/private/session-001
```

The output contains the original videos with their byte hashes and a session record. Each camera keeps its original timestamp integers and time base. Between the two endpoint cues, each primary frame has its nearest secondary exposure and signed timing difference. A usable pair has an `other_frame`. A null value retains the primary frame as a single-camera observation. If the independent cue exceeds the tolerance, the session records the discrepancy and yields zero qualified pairs. Repeated assignments can occur when one camera runs slower. The calibration and the dancer's movements still need independent measurement or annotation.

## Review the movement intervals

Open `review/annotate.html` in the imported session’s private worksheet. Each reviewer starts with a blank record. The timeline includes every primary exposure between the sync cues. The second camera appears when its exposure meets the session timing tolerance. The reviewer can play, step or seek, select the first and last exposures of one movement, and label the dancer, anatomical side, action, observed extent, confidence and visibility in each camera. Action-specific boundary instructions appear after choosing the action. Enter a technique observation or explain what prevented judgment. Use “Cannot identify dancer” when identity is ambiguous. [Try the worksheet on the virtual-camera recording](browser-camera-rehearsal/review/annotate.html) · [Action rubric](action-rubric.json)

Choose **Keep interval** to add an entry, then **Download review** to retain the JSON on the device. To correct a saved interval, open a fresh worksheet, resume the downloaded review, mark both bounds, select the earlier entry under **Revises**, enter the corrected observation and download the new record. It carries the original and revised entries. Each saved entry includes the authoring time on the reviewer’s device. The first and last frame buttons return to its source evidence. Give a second reviewer the blank worksheet for an independent reading.

To check an export against both original recordings and the cue alignment, run the command below. The verifier checks the rubric and session hashes, the per-camera endpoints and presentation timestamps, the number of matched exposures inside each interval, and the revision chain. Professional status is self-declared. Store private reviews with the authorized session media.

```sh
python3 verify_action_review.py /path/to/private/session-001/session.json /path/to/movement-review.json
```

The automated review uses synthetic footage and a scripted reviewer. It exercises missing camera evidence, a dancer identity correction, download and resume, and rejection of changed evidence. [Browser verification](browser-camera-rehearsal/action-review-check/verification.json)

The synthetic synchronization fixtures preserve the earlier character skin. Use them to check camera timing. The newer registered skin is the reference for comparing a raised wrist with the visible crown. [Surface fit across the basic motions](../coverage-v1/balance-pilot/dart-rig-skin-preflight.json)

The synthetic rehearsal uses two different camera views of a wave and an overhead raise. One recording starts 300 ms later and samples at 25 fps, while the primary samples at 50 fps. Its known Blender frame IDs stand in for independently marked visual cues. Every decoded video frame is checked against the corresponding native camera image. [Rehearsal results](synthetic-wave-raise/verification.json)

A second rehearsal uses three visible flashes and variable intervals between exposures in the side recording. Try marking all six onsets, or inspect the pairs made by the verified marks. [Mark the flashes](visible-cue-rehearsal/review/mark-cues.html) · [Play the aligned recordings](visible-cue-rehearsal/review/index.html) · [Browser and intake checks](visible-cue-rehearsal/verification.json)

The recorder rehearsal feeds two separate virtual cameras into the Page 3 Record button. The cameras show the same Blender performance from the front and side. The bottom strip on each view identifies the original Blender exposure. Both browser drafts were reloaded and downloaded before cue marking. The saved originals and exposure IDs allow each accepted pair to be checked independently. [Play the recordings](browser-camera-rehearsal/review/index.html) · [Recorder results](browser-camera-rehearsal/verification.json)

To reproduce the exposure check from the two saved WebM files, run the following from this directory. For a fresh browser capture, omit `--verify` and supply a new output directory. Fresh runs use Chromium's simulated camera and its recording clock.

```sh
uv run --offline --with pillow --with playwright python check_browser_capture.py browser-camera-rehearsal --verify
```
