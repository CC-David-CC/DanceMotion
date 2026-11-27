"""Run a real CPU Adam update twice from the unchanged returned GPU checkpoint.

This is a CPU implementation check at update2001, not a replay of the omitted
Step69 update1001 checkpoint and not a revision of Step69's failed fit result.
"""
from pathlib import Path
import hashlib
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1] / 'step69_return_reconstructed'
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from dm69_model import build_model
from dm69_train import (setup_runtime, load_tensors, input_bindings, implementation_bindings,
                        load_checkpoint, optimizer_for, update, predict_normalized, compare_tree,
                        cpu_tree, sha256)
from dm69_data import calculate_metrics


def tensors_hash(tree):
    records = []

    def walk(value, path):
        if isinstance(value, torch.Tensor):
            a = value.detach().cpu().contiguous()
            records.append({'path': path, 'dtype': str(a.dtype), 'shape': list(a.shape),
                            'sha256': hashlib.sha256(a.numpy().tobytes()).hexdigest()})
        elif isinstance(value, dict):
            for key in sorted(value, key=lambda x: (type(x).__name__, str(x))):
                walk(value[key], path + '/' + type(key).__name__ + ':' + str(key))
        elif isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                walk(item, path + '/' + str(i))
        else:
            records.append({'path': path, 'value': value})
    walk(tree, '')
    raw = json.dumps(records, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def main():
    before = sha256(ROOT / 'results/final.pt')
    assert before == '0ecf0369e3bc306a5c9af042c2695319490050633d4c70a72c1886e308ba1b76'
    device, runtime = setup_runtime('cpu')
    data, images, targets = load_tensors(ROOT / 'input', device)
    bindings, code = input_bindings(ROOT / 'input'), implementation_bindings()
    ids = [row['sample_id'] for row in data['rows']]
    results, states = [], []
    for trial in (1, 2):
        checkpoint = load_checkpoint(ROOT / 'results/final.pt', bindings=bindings,
                                     code=code, sample_ids=ids, step=2000)
        model = build_model().to(device)
        optimizer = optimizer_for(model)
        model.load_state_dict(checkpoint['model_state'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        torch.set_rng_state(checkpoint['rng_state']['cpu'])
        compare_tree(checkpoint['model_state'], model.state_dict())
        compare_tree(checkpoint['optimizer_state'], optimizer.state_dict())
        start = time.perf_counter()
        evidence = update(model, optimizer, images, targets)
        elapsed = time.perf_counter() - start
        assert evidence['gradient_l2_norm'] > 0
        changed = [k for k, v in model.state_dict().items()
                   if not torch.equal(v.detach().cpu(), checkpoint['model_state'][k])]
        assert changed
        assert all(float(v['step']) == 2001.0 for v in optimizer.state_dict()['state'].values())
        prediction = predict_normalized(model, images)
        state = {'model': cpu_tree(model.state_dict()), 'optimizer': cpu_tree(optimizer.state_dict()),
                 'prediction': prediction, 'cpu_rng': torch.get_rng_state()}
        states.append(state)
        xy = prediction.to(torch.float64).numpy() * 1280.0
        results.append({'trial': trial, 'actual_optimizer_updates': 1,
                        'resulting_optimizer_step': 2001, 'elapsed_update_seconds': elapsed,
                        'update': evidence, 'changed_parameter_tensor_count': len(changed),
                        'logical_numerical_state_sha256': tensors_hash(state),
                        'fit_metrics': calculate_metrics(xy, data['targets_xy'],
                                                        data['experiment']['joint_names'], data['rows'])})
    comparison = compare_tree(states[0], states[1], atol=0.0, rtol=0.0)
    assert results[0]['logical_numerical_state_sha256'] == results[1]['logical_numerical_state_sha256']
    assert sha256(ROOT / 'results/final.pt') == before
    assert input_bindings(ROOT / 'input') == bindings and implementation_bindings() == code
    report = {'schema': 'dancemotion.step70.actual_cpu_update_check.v1',
              'status': 'ACTUAL_CPU_ADAM_UPDATE_REPRODUCED', 'runtime': runtime,
              'source_checkpoint_sha256': before, 'source_step69_fit_goal_met': False,
              'source_bytes_unchanged': True, 'trial_count': 2, 'trials': results,
              'exact_state_comparison': comparison,
              'scope': 'Two actual model/Adam loads and single updates from the returned step2000 checkpoint '
                       'in one CPU process. No GPU execution, omitted midpoint replay, or full continuation run.',
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    path = OUT / 'actual_update.json'
    with path.open('x') as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')
    print(json.dumps({'status': report['status'], 'update_seconds': [r['elapsed_update_seconds'] for r in results],
                      'exact_max_difference': comparison['max_absolute_tensor_difference'],
                      'mean_px_after_one_cpu_update': results[0]['fit_metrics']['mean_error_px'],
                      'max_px_after_one_cpu_update': results[0]['fit_metrics']['max_error_px']}), flush=True)


if __name__ == '__main__':
    main()
