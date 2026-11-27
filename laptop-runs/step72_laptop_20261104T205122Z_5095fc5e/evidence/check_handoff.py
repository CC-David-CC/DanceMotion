"""Exercise ZIP installation and full return archives on a CPU-only interpreter.

The requested CUDA run must stop at its environment gate. No native captures,
optimizer updates or scientific learning results are produced by this check.
Use a new output directory outside the issued bundle.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def check(bundle, cpu_python, output):
    bundle, output = bundle.resolve(), output.resolve()
    assert bundle.is_file() and not output.exists()
    cpu = subprocess.run([str(cpu_python), '-B', '-c',
        'import torch; assert torch.version.cuda is None and not torch.cuda.is_available(); print(torch.__version__)'],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
    output.mkdir()
    run = output / 'step72_handoff_probe'

    def command(label, arguments, expected):
        print('STEP72_HANDOFF_CHECK ' + label, flush=True)
        completed = subprocess.run(arguments, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        log = output / (label + '.log')
        log.write_text(completed.stdout)
        assert completed.returncode == expected, (label, completed.returncode, completed.stdout[-4000:])
        return completed

    launch = [str(cpu_python), '-B', str(bundle), 'run', '--output', str(run), '--device', 'cuda:0']
    command('expected_cuda_failure', launch, 1)
    failure = json.loads((run / 'results/failure.json').read_bytes())
    assert failure['active_stage'] == 'environment' and 'Requested CUDA is unavailable' in failure['error']
    assert not (run / 'dataset.json').exists() and not (run / 'results/narrow').exists()
    archive = output / (run.name + '_failure_full.zip')
    assert archive.is_file()
    result = command('verify_full_failure_archive', [sys.executable, '-B', str(bundle), 'verify', str(archive)], 0)
    verified = json.loads(result.stdout)
    assert verified['status'] == 'FULL_RUN_ARCHIVE_VERIFIED'
    assert verified['all_payload_crc_and_sha256_checked']
    assert sha(archive) == verified['sha256']
    assert Path(str(archive) + '.sha256').read_text() == verified['sha256'] + '  ' + archive.name + '\n'
    with ZipFile(archive) as zipped:
        manifest = json.loads(zipped.read('archive_manifest.json'))
        inventory = {run.name + '/' + p.relative_to(run).as_posix(): sha(p)
                     for p in run.rglob('*') if p.is_file()}
        assert set(inventory) == set(manifest['files'])
        assert all(manifest['files'][name]['sha256'] == digest for name, digest in inventory.items())
        assert run.name + '/reference/results/final.pt' in inventory
        assert run.name + '/results/failure.json' in inventory
    before = dict(inventory)
    original_archive_sha = sha(archive)
    refusal = command('existing_run_refused', launch, 1)
    assert 'Keep the existing run and choose a new --output' in refusal.stdout
    after = {run.name + '/' + p.relative_to(run).as_posix(): sha(p) for p in run.rglob('*') if p.is_file()}
    assert before == after and sha(archive) == original_archive_sha
    manual = output / (run.name + '_manual_full.zip')
    manual_result = command('manual_full_backup', [sys.executable, '-B', str(bundle), 'archive',
        '--run', str(run), '--archive', str(manual)], 0)
    manual_receipt = json.loads(manual_result.stdout)
    manual_check = command('verify_manual_backup', [sys.executable, '-B', str(bundle), 'verify', str(manual)], 0)
    assert json.loads(manual_check.stdout)['sha256'] == manual_receipt['sha256'] == sha(manual)
    source_names = ['__main__.py', 'run.py', 'dm72_io.py', 'archive_run.py']
    with ZipFile(bundle) as zipped:
        implementations = {name: hashlib.sha256(zipped.read(name)).hexdigest() for name in source_names}
    report = {
        'schema': 'dancemotion.step72.zip_handoff_checks.v1',
        'status': 'REAL_ZIP_CLI_AND_FULL_BACKUP_CHECKS_PASSED',
        'scope': 'CPU-only failure-path check of actual issued CLI and backup commands; no GPU experiment performed.',
        'cpu_torch': cpu.stdout.strip(),
        'candidate_zip_sha256': sha(bundle),
        'implementation_sha256': implementations,
        'test_script_sha256': sha(Path(__file__)),
        'installation_completed_before_environment_gate': True,
        'expected_cuda_unavailable_failure_observed': True,
        'all_run_files_in_verified_failure_archive': True,
        'file_count': verified['file_count'],
        'directory_count': verified['directory_count'],
        'payload_bytes': verified['payload_bytes'],
        'starting_checkpoint_and_failure_receipt_archived': True,
        'sha256_sidecar_matches_archive': True,
        'existing_run_and_archive_preserved_on_repeat': True,
        'manual_archive_cli_and_verification_executed': True,
        'full_failure_archive_sha256': verified['sha256'],
        'manual_archive_sha256': manual_receipt['sha256'],
        'native_capture_or_learning_executed': False,
        'final_zip_manifest_verification_required_after_evidence_inclusion': True,
    }
    (output / 'checks.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': report['status'], 'report': str(output / 'checks.json')}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--cpu-python', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    check(args.bundle, args.cpu_python, args.output)
