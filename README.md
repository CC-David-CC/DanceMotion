# DanceMotion and DanceCoach

DanceMotion builds synthetic multicamera dance performances. DanceCoach uses them to study how to recover and discuss motion from camera recordings.

The [parent plan](plans/dancecoach-parent.md) describes the physics, data, perception and real-room rehearsal milestones. The [Kimodo pilot](DanceMotion-Kimodo-Pilot/README.md) documents the motion-generation pipeline.

## Reproduce a saved inference

With SSH access to the project artifact hosts, Bash, uv, and sha256sum, run `bash restore/run.sh`. The script retrieves a synthetic fixture and frozen weights, verifies their hashes, creates a Python environment and compares 18 predictions against the archived output. This is a reproducibility check for an experimental wrist model.

This initial source import includes the core sources, tests and Kimodo pilot. Additional DanceCoach application sources and artifact manifests are being migrated.
