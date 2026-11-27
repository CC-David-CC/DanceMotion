#!/usr/bin/env bash
set -euo pipefail
pilot_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$pilot_dir"
command -v git >/dev/null || { echo 'Install git before running setup.' >&2; exit 1; }
command -v c++ >/dev/null || { echo 'A C++ compiler is required by Kimodo MotionCorrection (Ubuntu: build-essential).' >&2; exit 1; }
python3 -c 'import sys; assert sys.version_info >= (3,10), "Python 3.10 or later is required"'
python3 -c 'import pathlib, sysconfig; assert (pathlib.Path(sysconfig.get_path("include")) / "Python.h").is_file(), "Python development headers are required (Ubuntu: python3-dev)"'
python3 -m venv .venv
export PATH="$pilot_dir/.venv/bin:$PATH"
python -m pip install --upgrade pip setuptools wheel cmake ninja pybind11
python -m pip install 'torch==2.9.1' --index-url https://download.pytorch.org/whl/cu128
export CMAKE_PREFIX_PATH="$(python -m pybind11 --cmakedir)${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
python -m pip install --no-build-isolation 'kimodo @ git+https://github.com/nv-tlabs/kimodo.git@e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954' 'mujoco==4.0.1' pillow
python -m pip check
python -c 'import torch; print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda); assert torch.cuda.is_available(), "CUDA is unavailable: inspect your NVIDIA driver/PyTorch compatibility before generating"; print("GPU:", torch.cuda.get_device_name())'
echo 'Installation complete. Authorize the official Llama-3-8B-Instruct text encoder on Hugging Face, then use .venv/bin/hf auth login if this machine is not already signed in.'
echo 'Run: bash run.sh /absolute/path/to/a/new/pilot-output-directory'
