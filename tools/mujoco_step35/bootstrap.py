"""Bind the already accepted Step 34 adapter without modifying it."""
from pathlib import Path
import hashlib
import importlib.util
import sys

BRIDGE_SHA256 = '607f2bc9783780ba5dad00ec6b11bac5c75c181030c13cb52b94da2e18c90ed4'


def load_bridge(project):
    root = Path(project).resolve()
    path = root / 'tools/mujoco_step34/pose_bridge.py'
    for parent in (path, *path.parents):
        if parent == root:
            break
        if parent.is_symlink():
            raise ValueError(f'Refusing symlink: {parent}')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BRIDGE_SHA256:
        raise ValueError('Step 34 adapter differs from the accepted version; stop for inspection')
    previous = sys.modules.get('pose_bridge')
    if previous is not None:
        if Path(previous.__file__).resolve() != path:
            raise ValueError('Another pose_bridge module is already imported')
        return previous, {str(path): raw}
    spec = importlib.util.spec_from_file_location('pose_bridge', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules['pose_bridge'] = module
    spec.loader.exec_module(module)
    return module, {str(path): raw}
