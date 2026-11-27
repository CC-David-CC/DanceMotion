"""Bounded real-CPU validation of Step70, never a completed learning experiment.

Each branch runs three real production-loop updates in a fresh process. A third
process reloads both genuine step2003 checkpoints. No Step70 completion report
is generated and the production completed-checkpoint loader must reject them.
"""
from pathlib import Path
import argparse
import copy
import json
import os
import subprocess
import sys
import time


def write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--phase', choices=('all', 'control', 'lower_lr', 'readback'), default='all')
    args = parser.parse_args()
    args.package = args.package.resolve()
    args.output = args.output.resolve()
    if args.phase == 'all':
        args.output.mkdir(parents=True, exist_ok=False)
        children = []
        for phase in ('control', 'lower_lr', 'readback'):
            started = time.perf_counter()
            result = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()),
                                     '--package', str(args.package), '--output', str(args.output),
                                     '--phase', phase], check=False, text=True, capture_output=True,
                                    timeout=120)
            (args.output / (phase + '.log')).write_text(result.stdout + result.stderr, encoding='utf-8')
            children.append({'phase': phase, 'returncode': result.returncode,
                             'elapsed_seconds': time.perf_counter() - started})
            if result.returncode:
                print(result.stdout + result.stderr, flush=True)
                raise SystemExit(result.returncode)
        receipt = json.loads((args.output / 'readback.json').read_text())
        receipt['observed_child_exits'] = children
        write(args.output / 'checks.json', receipt)
        print(json.dumps({k: receipt[k] for k in ('status', 'actual_updates_per_branch',
                                                'source_files_unchanged', 'fresh_process_count',
                                                'partial_checkpoints_rejected_as_completed')}))
        return

    sys.path.insert(0, str(args.package))
    import numpy as np
    import torch
    from dm70_learning import (prepare, checkpoint_record, prediction_record, native_xy,
                               measurements, state_digest, current_bindings, input_tensor_bindings,
                               read_prediction, load_branch_checkpoint, sha)
    from dm70_worker import run_iterations
    from dm70_verify import assert_summary_equal

    branch = args.phase if args.phase != 'readback' else 'control'
    ctx = prepare(args.package, branch, 'cpu')
    ref = ctx.reference
    source_memory_before = state_digest(ctx.source)
    source_files_before = current_bindings(ctx)
    if args.phase in ('control', 'lower_lr'):
        output = args.output / branch
        output.mkdir(exist_ok=False)
        progress = []
        started = time.perf_counter()
        first = run_iterations(ctx, 3, on_progress=lambda local, info, pred: progress.append(
            {'additional_updates': local, **info, **measurements(ctx, native_xy(pred))}))
        elapsed = time.perf_counter() - started
        prediction = ref.train.predict_normalized(ctx.model, ctx.images)
        checkpoint = checkpoint_record(ctx, prediction, 2003)
        receipt = ref.train.save_checkpoint(output / 'partial_step2003.pt', checkpoint)
        ref.train.write_json(output / 'predictions.json', prediction_record(ctx, prediction, 2003))
        assert source_memory_before == state_digest(ctx.source), 'CPU Adam aliased the source state'
        assert current_bindings(ctx) == source_files_before
        assert input_tensor_bindings(ctx.data, ctx.images, ctx.targets) == ctx.tensor_bindings
        try:
            checkpoint_record(ctx, prediction, 4000)
        except ValueError as error:
            rejected_false_step = str(error)
        else:
            raise AssertionError('Three updates were incorrectly accepted as 2000')
        record = {'scope': 'Actual CPU release check; partial update2003 only. No full continuation outcome.',
                  'pid': os.getpid(), 'branch': branch, 'runtime': ctx.runtime,
                  'actual_optimizer_updates': 3, 'resulting_optimizer_step': 2003,
                  'initial_state': ctx.initial_state, 'tensor_bindings': ctx.tensor_bindings,
                  'bindings': ctx.bindings, 'first_update': first, 'progress': progress,
                  'source_memory_unchanged': True, 'source_files_unchanged': True,
                  'elapsed_three_update_seconds': elapsed, 'checkpoint': receipt,
                  'prediction_sha256': sha(output / 'predictions.json'),
                  'measurements': measurements(ctx, native_xy(prediction)),
                  'false_completed_step_rejected': rejected_false_step}
        write(output / 'check.json', record)
        print(json.dumps({'branch': branch, 'step': 2003, 'pid': os.getpid(), 'seconds': elapsed}))
        return

    branch_records = {}
    readbacks = {}
    start_keys = ('model_sha256', 'adam_before_learning_rate_sha256', 'active_rng_sha256')
    for branch in ('control', 'lower_lr'):
        output = args.output / branch
        info = json.loads((output / 'check.json').read_text())
        branch_records[branch] = info
        ref.train.compare_environment(info['runtime'], ctx.runtime)
        assert info['bindings'] == ctx.bindings and info['tensor_bindings'] == ctx.tensor_bindings
        assert all(info['initial_state'][key] == ctx.initial_state[key] for key in start_keys)
        try:
            load_branch_checkpoint(output / 'partial_step2003.pt', ctx, branch=branch)
        except ValueError as error:
            partial_rejection = str(error)
        else:
            raise AssertionError('The completed-run loader accepted a partial checkpoint')
        checkpoint = torch.load(output / 'partial_step2003.pt', map_location='cpu', weights_only=True)
        assert checkpoint['step'] == 2003 and checkpoint['additional_updates_completed'] == 3
        assert sha(output / 'partial_step2003.pt') == info['checkpoint']['sha256']
        model = ref.model.build_model().to(ctx.device)
        model.load_state_dict(checkpoint['model_state'], strict=True)
        optimizer = ref.train.optimizer_for(model)
        optimizer.load_state_dict(copy.deepcopy(checkpoint['optimizer_state']))
        assert all(float(state['step']) == 2003 for state in optimizer.state_dict()['state'].values())
        model_readback = ref.train.compare_tree(checkpoint['model_state'], model.state_dict(), atol=0.0, rtol=0.0)
        adam_readback = ref.train.compare_tree(checkpoint['optimizer_state'], optimizer.state_dict(), atol=0.0, rtol=0.0)
        prediction = ref.train.predict_normalized(model, ctx.images)
        inference_readback = ref.train.compare_tree(checkpoint['prediction_normalized'], prediction, atol=0.0, rtol=0.0)
        recorded = read_prediction(output / 'predictions.json', ctx, step=2003, branch=branch)
        assert np.array_equal(native_xy(prediction), recorded)
        assert_summary_equal(info['measurements'], measurements(ctx, recorded), 'Partial CPU readback metrics')
        readbacks[branch] = {'model': model_readback, 'adam': adam_readback,
                            'prediction': inference_readback, 'native_pixel_values_exact': True,
                            'partial_completed_loader_rejection': partial_rejection}
        del model, optimizer, checkpoint
    assert branch_records['control']['pid'] != branch_records['lower_lr']['pid'] != os.getpid()
    assert all(info['pid'] != os.getpid() for info in branch_records.values())
    assert source_memory_before == state_digest(ctx.source)
    assert current_bindings(ctx) == source_files_before
    record = {'schema': 'dancemotion.step70.actual_cpu_continuation_check.v1',
              'status': 'ACTUAL_CPU_PAIRED_CONTINUATION_COMPONENTS_VERIFIED',
              'scope': 'Two fresh CPU workers each ran three updates; a third fresh CPU process loaded both partial checkpoints. This does not execute or validate the full 2000-update paired experiment.',
              'actual_updates_per_branch': 3, 'resulting_optimizer_step': 2003,
              'fresh_process_count': 3, 'readback_pid': os.getpid(), 'runtime': ctx.runtime,
              'source_checkpoint_sha256': ctx.bindings['source_checkpoint_sha256'],
              'implementation_sha256': ctx.bindings['step70_implementation_sha256'],
              'source_step69_fit_goal_met': False, 'source_files_unchanged': True,
              'source_in_memory_unchanged': True, 'common_start_verified': True,
              'strict_runtime_match': True, 'partial_checkpoints_rejected_as_completed': True,
              'production_completion_report_created': False, 'gpu_run_performed': False,
              'branch_checks': branch_records, 'fresh_readbacks': readbacks,
              'script_sha256': sha(Path(__file__))}
    write(args.output / 'readback.json', record)
    print(json.dumps({'status': record['status'], 'pid': os.getpid()}))


if __name__ == '__main__':
    main()
