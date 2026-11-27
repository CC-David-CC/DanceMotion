"""Apply the frozen single-ankle counter independently to both anatomical sides."""
import argparse
import json
from pathlib import Path

from count_rgb_rises import count


def bilateral_counts(records, calibration):
    results = {}
    for index, side in enumerate(('left', 'right')):
        selected = [dict(stream=row['stream'], frame=row['frame'],
                         ankles=[row['ankles'][index]]) for row in records]
        results[side] = count(selected, calibration)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('predictions', 'calibration', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    records = json.loads(args.predictions.read_text())['records']
    calibration = json.loads(args.calibration.read_text())
    args.output.write_text(json.dumps(bilateral_counts(records, calibration), indent=2) + '\n')
