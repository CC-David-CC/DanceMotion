# DanceMotion RGB baseline inference

This directory contains the verified Step 69 starting checkpoint (source.pt, update 2000; the historical fit target was missed) and the narrow and broad Step 72 final checkpoints (update 4000). The latter continued from the same model and Adam state for 2000 updates on four or 64 states. See ../../recovery/step72_iteration/decision.md for transfer results and limitations.

Use Python 3.14 with torch==2.14.1, numpy==2.5.4 and pillow==13.0.0. Video decoding also requires ffmpeg and ffprobe on PATH. From this directory:

    python infer.py example.png --model source
    python infer.py take.mp4 --model narrow --device cuda > take.jsonl

Pillow bilinearly resizes the entire displayed RGB frame to 640 by 360. Each float32 channel is divided by 255. The model returns 32 unconstrained joint centers with both axes normalized by training image width. The command maps them back to the displayed frame and emits continuous top-left image coordinates, displayed dimensions, elapsed presentation time and the checkpoint hash. Non-16:9 images are stretched to the training shape. The timestamps preserve the source frame spacing. The original scope is a single synthetic dancer in the studio; this model has no visibility, detection, identity or confidence output. Its predictions on phone videos need independent evaluation.

manifest.json names the joints and skeleton edges and gives expected points on example.png for all three checkpoints. The source architecture is copied unmodified from the verified release. The CLI permits loading only the bundled weights matching their manifest digests.

To inspect the predictions against their displayed frames, run:

    python overlay.py take.mp4 take.jsonl review.html

Open review.html beside the source video. The overlay uses the media timeline, checks every prediction timestamp against ffprobe, and supports seeking and toggling predictions. Keep the generated HTML private for a private take; it embeds all predicted joints.
