#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../.."
export PYTHONDONTWRITEBYTECODE=1
printf '\nSTEP39_INSTALL_AND_PREFLIGHT (no simulation or Blender yet)\n'
python3 -B -u "$HERE/install.py" --apply
printf '\nSTEP39_IMPORT_ACTUAL_RECORDING (not the desired target)\n'
python3 -B -u src/recorded_motion.py --output-name physics_step39
printf '\nSTEP39_NATIVE_BLENDER_EXPORT_AND_READBACK (no MuJoCo stepping)\n'
blender --factory-startup --disable-autoexec -b -t 2 --python-exit-code 1 \
  --python src/inspection_scene.py -- data/physics_step39.json \
  --output-name physics_step39_inspection --viewport-shading rendered
