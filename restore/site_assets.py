"""Download and checksum the public assets for one or all numbered pages."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / 'dancecoach/site'


def restore(name, digest):
    target = ROOT / name
    if target.is_file() and hashlib.file_digest(target.open('rb'), 'sha256').hexdigest() == digest:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
        temp = Path(output.name)
    try:
        checksum = hashlib.sha256()
        with urlopen('https://arpa.net.ai/dancecoach/' + quote(name), timeout=60) as source, temp.open('wb') as output:
            while block := source.read(1024 * 1024):
                checksum.update(block)
                output.write(block)
        if checksum.hexdigest() != digest:
            raise ValueError(f'Published content changed for {name}')
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('page', choices=[str(n) for n in range(11)] + ['all'])
    args = parser.parse_args()
    manifest = json.loads((HERE / 'site-assets.json').read_text())
    names = [n for n in manifest if args.page == 'all' or n.split('/')[0] == args.page]
    for name in names:
        restore(name, manifest[name])
    print(f'Verified {len(names)} assets')
