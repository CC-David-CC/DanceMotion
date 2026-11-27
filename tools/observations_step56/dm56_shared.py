"""Bind the unchanged Step55 reader by path and expected bytes, before importing it."""
from __future__ import annotations
import hashlib
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
WORK = 'data/observations_step56'
VIEW = 'renders/observations_step56'
RETURN = 'data/observations_step56_return.zip'

def bind(root: Path):
    root = Path(root).expanduser().resolve()
    checkpoint = json.loads((HERE / 'checkpoint.json').read_text())
    folder = root / 'tools/observations_step55'
    for part in ('tools', 'tools/observations_step55'):
        if (root / part).is_symlink():
            raise ValueError('Shared module directory is a symlink: ' + part)
    for name in ('dm55_io', 'dm55_catalog', 'dm55_adapter'):
        path = folder / (name + '.py')
        if path.is_symlink() or not path.is_file():
            raise ValueError('Missing/linked shared module: ' + str(path))
        rel = path.relative_to(root).as_posix()
        if hashlib.sha256(path.read_bytes()).hexdigest() != checkpoint['files'][rel]:
            raise ValueError('Shared reader changed; preserve the edit: ' + rel)
        if name in sys.modules and Path(sys.modules[name].__file__).resolve() != path:
            raise ValueError('Foreign shared module already imported: ' + name)
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    io, catalog, adapter = [importlib.import_module(n) for n in ('dm55_io', 'dm55_catalog', 'dm55_adapter')]
    for module in (io, catalog, adapter):
        if Path(module.__file__).resolve().parent != folder:
            raise ValueError('Shared module resolved outside the project')
    return SimpleNamespace(io=io, catalog=catalog, adapter=adapter, root=root)
