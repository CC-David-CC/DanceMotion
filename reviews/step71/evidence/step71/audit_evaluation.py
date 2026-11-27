"""Independent data/source audit of completed Step71 frozen CPU evaluation.

This script imports neither Torch nor the evaluation implementation. It performs
no model forward or optimizer update. Metrics are independently recomputed from
the emitted native-pixel predictions and the original annotated target arrays.
"""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import ast
import hashlib
import json
import math

import numpy as np
import PIL
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'work/step71_review_package'
SOURCE70 = ROOT / 'work/step70_return/step70'
ZIP70 = ROOT / 'upload/step70_full.zip'
ZIP67 = ROOT / 'upload/motion_step67_return.zip'
OUTPUT = Path(__file__).resolve().parent
HANDS = ('left_wrist', 'left_palm', 'left_fingertip', 'right_wrist', 'right_palm', 'right_fingertip')
CAMERAS = ['room_NE', 'room_NW', 'room_SW', 'room_SE', 'camera_sweep_001']
FRAMES = {'synchronous': [1, 251, 351, 551, 901, 1401],
          'cross_phase': [1, 351, 412, 551, 901, 1401]}
COMPARE_COUNT = 0
MAX_FLOAT_DIFFERENCE = 0.0


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    def pairs(items):
        value = {}
        for key, item in items:
            assert key not in value, ('Duplicate key', key)
            value[key] = item
        return value

    def bad(value):
        raise AssertionError('Nonfinite JSON constant: ' + value)

    def walk(value):
        if isinstance(value, float):
            assert math.isfinite(value)
        elif isinstance(value, dict):
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    raw = path if isinstance(path, bytes) else Path(path).read_bytes()
    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)
    walk(value)
    return value


def same(expected, recorded, location=''):
    global COMPARE_COUNT, MAX_FLOAT_DIFFERENCE
    if isinstance(expected, dict):
        assert set(expected) == set(recorded), (location, set(expected) ^ set(recorded))
        for key in expected:
            same(expected[key], recorded[key], location + '/' + key)
    elif isinstance(expected, list):
        assert isinstance(recorded, list) and len(expected) == len(recorded), location
        for i, (left, right) in enumerate(zip(expected, recorded)):
            same(left, right, location + '/' + str(i))
    elif isinstance(expected, float):
        assert isinstance(recorded, (int, float)) and not isinstance(recorded, bool), location
        diff = abs(expected - recorded)
        MAX_FLOAT_DIFFERENCE = max(MAX_FLOAT_DIFFERENCE, diff)
        assert math.isclose(expected, recorded, rel_tol=1e-12, abs_tol=1e-10), (location, expected, recorded)
        COMPARE_COUNT += 1
    else:
        assert expected == recorded, (location, expected, recorded)
        COMPARE_COUNT += 1


def array_record(value):
    a = np.ascontiguousarray(value)
    assert np.isfinite(a).all()
    return {'shape': list(a.shape), 'dtype': str(a.dtype), 'sha256': sha_bytes(a.tobytes()), 'bytes': a.nbytes}


def stats(error, with_above=False):
    error = np.asarray(error, dtype=np.float64)
    assert error.size > 0 and np.isfinite(error).all()
    result = {'joint_observations': int(error.size),
              'mean_error_px': float(error.mean()),
              'median_error_px': float(np.median(error)),
              'p95_error_px': float(np.quantile(error, 0.95, method='linear')),
              'max_error_px': float(error.max()),
              'mean_squared_euclidean_error_px2': float((error ** 2).mean())}
    if with_above:
        result['above_8px_count'] = int((error > 8.0).sum())
    return result


def measures(predictions, targets, indices, rows, joints):
    indices = np.asarray(indices, dtype=np.int64)
    sample_rows = [rows[i] for i in indices]
    truth, estimated = targets[indices], predictions[indices]
    errors = np.sqrt(np.square(estimated - truth).sum(axis=2))
    full = stats(errors)
    full['per_case'] = {}
    full['per_camera'] = {}
    for key, output in (('case', 'per_case'), ('camera_id', 'per_camera')):
        for value in sorted({row[key] for row in sample_rows}):
            selection = [i for i, row in enumerate(sample_rows) if row[key] == value]
            full[output][value] = stats(errors[selection])
    full['per_image'] = [dict(sample_id=row['sample_id'], case=row['case'], source_frame=row['source_frame'],
                              camera_id=row['camera_id'], **stats(errors[i])) for i, row in enumerate(sample_rows)]
    full['per_joint'] = [dict(joint_name=name, **stats(errors[:, i])) for i, name in enumerate(joints)]
    moving = np.asarray([row['camera_id'] == 'camera_sweep_001' for row in sample_rows])
    hand_indices = [joints.index(name) for name in HANDS]
    grouped = {'fixed': stats(errors[~moving], True), 'moving': stats(errors[moving], True),
               'distal_hands': stats(errors[:, hand_indices], True)}
    response = {}
    for camera in sorted({row['camera_id'] for row in sample_rows}):
        chosen = [i for i, row in enumerate(sample_rows) if row['camera_id'] == camera]
        a, b = truth[chosen], estimated[chosen]
        a = a - a.mean(axis=0, keepdims=True)
        b = b - b.mean(axis=0, keepdims=True)
        energy_a, energy_b = float((a*a).sum()), float((b*b).sum())
        response[camera] = {'sample_count': len(chosen),
                            'response_gain': float((a*b).sum())/energy_a if energy_a else None,
                            'target_centered_energy_px2': energy_a,
                            'predicted_centered_energy_px2': energy_b,
                            'centered_residual_sse_px2': float(((b-a)**2).sum()),
                            'target_variation_rms_px': float(np.sqrt((a*a).sum(axis=2).mean())),
                            'predicted_variation_rms_px': float(np.sqrt((b*b).sum(axis=2).mean()))}
    wi,wj = np.unravel_index(np.argmax(errors), errors.shape)
    worst = {'sample_id': sample_rows[wi]['sample_id'], 'case': sample_rows[wi]['case'],
             'source_frame': sample_rows[wi]['source_frame'], 'camera_id': sample_rows[wi]['camera_id'],
             'joint_name': joints[wj], 'error_px': float(errors[wi,wj])}
    return {'sample_count': len(indices), 'fit_metrics': full, 'grouped_metrics': grouped,
            'within_camera_response': response, 'above_8px_count': int((errors>8).sum()),
            'worst_observation': worst}


def main():
    files_before = {name:sha(PACKAGE/name) for name in
                    ('dataset.json','predictions.json','report.json','input_provenance.json',
                     'dm71_evaluate.py','dm71_dataset.py')}
    dataset = read(PACKAGE/'dataset.json')
    predictions = read(PACKAGE/'predictions.json')
    report = read(PACKAGE/'report.json')
    provenance = read(PACKAGE/'input_provenance.json')
    same(dataset['provenance'], provenance, 'dataset provenance')
    same(report['dataset_provenance'], provenance, 'report provenance')
    same(dataset['rows'], provenance['rows'], 'provenance rows')
    assert report['status'] == 'FROZEN_CHECKPOINT_CPU_FRAME_DIAGNOSTIC_COMPLETE'
    assert report['optimizer_updates'] == 0
    assert report['all_original_files_and_numerical_states_unchanged'] is True
    assert report['checkpoint_selected_or_promoted'] is False
    assert report['same_device_cuda_verifier_called_or_modified'] is False
    assert report['independent_generalization_test'] is False
    assert report['source_training_approval_changed'] is False
    assert report['source_family_count'] == 1 and report['split_assignment'] == 'unassigned'
    assert report['original_step69_fit_goal_met'] is False
    assert report['original_step70_fit_goal_met'] == {'control':False, 'lower_lr':False}
    assert provenance['source_family_count'] == 1 and provenance['source_episode_count'] == 2
    assert provenance['all_sixty_candidates_retained'] is True and provenance['duplicates_silently_excluded'] is False
    assert provenance['source_training_approved'] is False and provenance['source_dataset_status_changed'] is False
    assert provenance['independent_generalization_test'] is False
    assert report['fixed_batch_size'] == 20 and report['batch_count_per_model'] == 3
    assert set(predictions['models']) == set(report['models']) == {'baseline','control','lower_lr'}
    for name,value in report['implementation_sha256'].items():
        assert sha(PACKAGE/name) == value
    assert provenance['dataset_builder_sha256'] == sha(PACKAGE/'dm71_dataset.py')
    assert report['step67_archive_sha256'] == provenance['step67_archive']['sha256'] == sha(ZIP67)
    assert sha(ZIP67) == 'df78b6cfb78274211094a808140007e4072d52732d39f71899df7073dddb8e53'

    source70_hashes = {}
    with ZipFile(ZIP70) as archive70:
        original_manifest = read(archive70.read('archive_manifest.json'))
        expected_names = {name.removeprefix('step70/') for name in original_manifest['files']}
        actual_names = {p.relative_to(SOURCE70).as_posix() for p in SOURCE70.rglob('*') if p.is_file()}
        assert actual_names == expected_names
        for name in sorted(actual_names):
            current = sha(SOURCE70/name)
            assert current == original_manifest['files']['step70/'+name]['sha256']
            source70_hashes[name] = current
    assert len(source70_hashes) == 139
    assert source70_hashes['SHA256SUMS.json'] == report['source_step70_package_manifest_sha256']
    reference = SOURCE70/'reference/input'
    original_experiment = read(reference/'experiment.json')
    original_targets = read(reference/'targets.json')
    original_sensors = read(reference/'sensors.json')
    source_provenance = read(reference/'provenance.json')
    native_verification = read(SOURCE70/'results/verification.json')
    input_hashes = {p.relative_to(reference).as_posix():sha(p) for p in reference.rglob('*') if p.is_file()}
    same(input_hashes, provenance['reference_input_files_sha256'], 'reference input binding')
    assert source_provenance['common_experiment_ancestors'] == provenance['common_experiment_ancestors']
    assert len(provenance['common_experiment_ancestors']) == 2

    rows, names = dataset['rows'], dataset['joint_names']
    same(names, original_experiment['joint_names'], 'original joint order')
    same(names, original_targets['joint_names'], 'original target joint order')
    same(names, predictions['joint_names'], 'prediction joint order')
    same(dataset['skeleton_edges'], original_targets['skeleton_edges'], 'skeleton')
    assert len(names) == 32 and len(rows) == 60
    assert len({row['sample_id'] for row in rows}) == 60
    assert len({row['world_sample_id'] for row in rows}) == 12
    assert [(row['case'],row['source_frame'],row['camera_id']) for row in rows] == [
        (case, frame, camera) for case, frames in FRAMES.items() for frame in frames for camera in CAMERAS]
    truth = np.asarray(dataset['targets_xy'], dtype=np.float64)
    assert truth.shape == (60,32,2) and np.isfinite(truth).all()
    assert np.array_equal(truth, np.asarray([r['pixel_xy'] for r in rows], dtype=np.float64))
    fit, unused = dataset['fit_indices'], dataset['unused_indices']
    assert len(fit)==20 and len(unused)==40 and set(fit).isdisjoint(unused)
    assert sorted(fit+unused)==list(range(60))
    assert [rows[i]['sample_id'] for i in fit] == [r['sample_id'] for r in original_targets['rows']]
    assert [rows[i]['subset'] for i in fit] == ['fit']*20
    assert [rows[i]['subset'] for i in unused] == ['unused']*40
    for i,j in enumerate(fit):
        for key,value in original_targets['rows'][i].items():
            same(value, rows[j][key], 'fit target metadata/'+key)

    proofs = {case:read(reference/'source_proofs'/f'{case}.json') for case in FRAMES}
    episodes = {entry['case']:entry for entry in source_provenance['episodes']}
    proof_views = {}
    for case, proof in proofs.items():
        assert proof['split_assignment'] == 'unassigned'
        assert proof['episode_id'] == episodes[case]['episode_id']
        for frame in proof['frames']:
            assert frame['complete_actor_ids']==['dancer_001'] and frame['joint_target_count']==32
            for view in frame['views']:
                proof_views[(case,frame['source_frame'],view['camera_id'])] = (frame,view)
    resized_images=[]
    arrays_hashes={}
    with ZipFile(ZIP67) as archive67:
        manifest67=read(archive67.read('return_manifest.json'))
        annotations={name:read(archive67.read(name)) for name in provenance['annotation_sha256']}
        for name,ann in annotations.items():
            raw=archive67.read(name)
            assert sha_bytes(raw)==provenance['annotation_sha256'][name]==manifest67['files'][name]
            bound=source_provenance['original_annotations'][name]
            assert raw==(reference/bound['path']).read_bytes()
            assert ann['joint_names']==names and ann['skeleton_edges']==dataset['skeleton_edges']
        for i,row in enumerate(rows):
            ann=annotations[row['annotation_path']]
            image=ann['images'][row['image_index']]
            person=image['people'][row['person_index']]
            assert person['id']==row['actor_id']=='dancer_001' and len(image['people'])==1
            assert image['source_frame']==row['source_frame'] and image['camera_id']==row['camera_id']
            assert image['time_seconds']==row['timestamp_s']
            assert image['path']==row['original_image_path']
            target=np.asarray([person['joints'][joint]['pixel_xy'] for joint in names],dtype=np.float64)
            assert np.array_equal(target,truth[i]), 'Native target labels changed'
            assert array_record(target)['sha256']==row['pixel_target_sha256']
            frame,view=proof_views[(row['case'],row['source_frame'],row['camera_id'])]
            assert row['sample_id']==view['observation_id']
            assert row['world_sample_id']==frame['world_sample_id']
            assert row['timestamp_s']==frame['timestamp_s']
            assert row['episode_id']==episodes[row['case']]['episode_id']
            assert row['lineage_tokens']==episodes[row['case']]['lineage_tokens']
            raw=archive67.read(row['original_image_path'])
            assert raw==(PACKAGE/row['image_path']).read_bytes()
            raw_hash=sha_bytes(raw)
            assert raw_hash==row['png_sha256']==row['review_image_sha256']==view['png_sha256']
            assert raw_hash==manifest67['files'][row['original_image_path']]==image['file']['sha256']
            assert len(raw)==image['file']['bytes']
            with Image.open(BytesIO(raw)) as native_image:
                assert native_image.mode=='RGB' and native_image.format=='PNG' and native_image.size==(1280,720)
                native_image.load()
                assert sha_bytes(native_image.tobytes())==row['decoded_rgb_sha256']
                resized=np.asarray(native_image.resize((640,360),resample=Image.Resampling.BILINEAR),dtype=np.uint8).copy()
            assert sha_bytes(resized.tobytes())==row['resized_rgb_sha256']
            resized_images.append(resized)
    images=np.stack(resized_images)
    del resized_images
    same(array_record(images),provenance['array_bindings']['rgb_uint8_nhwc'],'all RGB array')
    same(array_record(truth),provenance['array_bindings']['native_targets_float64_njc'],'all target array')
    for position,i in enumerate(fit):
        sensor=original_sensors[position]
        assert sensor['sample_id']==rows[i]['sample_id']
        assert (reference/sensor['image_path']).read_bytes()==(PACKAGE/rows[i]['image_path']).read_bytes()
    normalized=np.ascontiguousarray(images.transpose(0,3,1,2),dtype=np.float32)
    normalized/=np.float32(255.0)
    same(array_record(normalized),report['normalized_sixty_image_tensor'],'normalized sixty RGB')
    expected_fit_bindings={
        'decoded_rgb_uint8_nhwc':array_record(images[fit]),
        'normalized_rgb_float32_nchw':array_record(normalized[fit]),
        'normalized_targets_float32_njc':array_record((truth[fit]/1280.0).astype(np.float32)),
        'native_targets_float64_njc':array_record(truth[fit]),
    }
    same(expected_fit_bindings,report['cpu_fit_tensor_bindings'],'CPU fit tensors')
    same(native_verification['tensor_bindings'],report['source_cuda_fit_tensor_bindings'],'recorded CUDA fit tensors')
    for key in expected_fit_bindings:
        if key!='normalized_rgb_float32_nchw':
            same(expected_fit_bindings[key],report['source_cuda_fit_tensor_bindings'][key],'identical native fit tensors/'+key)
    assert report['cpu_and_cuda_fit_tensor_bindings_equal']==(
        expected_fit_bindings==report['source_cuda_fit_tensor_bindings'])
    # CPU division and the recorded CUDA RGB binding are deliberately compared
    # as cross-device observations. Reconstruct a float32 reciprocal multiply
    # independently to diagnose the byte difference; no Torch or GPU runs here.
    raw_float=np.ascontiguousarray(images[fit].transpose(0,3,1,2),dtype=np.float32)
    reciprocal_normalized=raw_float*np.float32(1.0/255.0)
    reciprocal_record=array_record(reciprocal_normalized)
    same(reciprocal_record,report['source_cuda_fit_tensor_bindings']['normalized_rgb_float32_nchw'],
         'CPU reconstruction matching recorded CUDA RGB hash')
    normalization_gap=reciprocal_normalized-normalized[fit]
    normalized_rgb_cross_device={
        'bit_identical':False,
        'reported_bit_identity_flag_is_correct':True,
        'cpu_division_sha256':expected_fit_bindings['normalized_rgb_float32_nchw']['sha256'],
        'recorded_cuda_sha256':report['source_cuda_fit_tensor_bindings']['normalized_rgb_float32_nchw']['sha256'],
        'cpu_float32_reciprocal_multiply_matches_recorded_cuda_hash':True,
        'maximum_absolute_normalized_channel_difference':float(np.max(np.abs(normalization_gap))),
        'different_channel_values':int(np.count_nonzero(normalization_gap)),
        'total_channel_values':int(normalization_gap.size),
        'scope':'CPU NumPy reconstruction of reciprocal multiplication matches the full recorded CUDA tensor hash. This is not a GPU runtime replay or a claim about all internal kernel arithmetic.'}
    arithmetic_receipt=read(OUTPUT/'rgb_arithmetic_comparison.json')
    assert normalized_rgb_cross_device['cpu_division_sha256']==arithmetic_receipt['native_cpu_division_sha256']
    assert normalized_rgb_cross_device['recorded_cuda_sha256']==arithmetic_receipt['diagnostic_reciprocal_multiplication_sha256']
    assert normalized_rgb_cross_device['maximum_absolute_normalized_channel_difference']==arithmetic_receipt['maximum_absolute_component_difference']
    assert normalized_rgb_cross_device['different_channel_values']==arithmetic_receipt['different_component_count']
    normalized_rgb_cross_device['existing_arithmetic_receipt_sha256']=sha(OUTPUT/'rgb_arithmetic_comparison.json')
    del raw_float,reciprocal_normalized,normalization_gap
    del normalized

    duplicate_keys=('png_sha256','decoded_rgb_sha256','resized_rgb_sha256','pixel_target_sha256')
    duplicated={}
    for key in duplicate_keys:
        by_hash={}
        for row in rows:by_hash.setdefault(row[key],[]).append(row['sample_id'])
        duplicate_groups=[{'sha256':value,'members':members} for value,members in sorted(by_hash.items()) if len(members)>1]
        same(duplicate_groups,provenance['duplicate_groups'][key],'duplicate inventory/'+key)
        assert len(by_hash)==provenance['unique_observation_counts'][key]
        assert len({rows[i][key] for i in unused})==provenance['unused_unique_observation_counts'][key]
        overlap=sorted({rows[i][key] for i in fit}&{rows[i][key] for i in unused})
        same(overlap,provenance['fit_unused_exact_overlaps'][key],'fit unused overlap/'+key)
        assert overlap==[]
        duplicated[key]=duplicate_groups
    seen={}
    unique_unused=[]
    for i in unused:
        key=sha_bytes(images[i].tobytes())
        if key in seen:assert np.array_equal(truth[i],truth[seen[key]])
        else:seen[key]=i;unique_unused.append(i)
    del images
    assert len(unique_unused)==35
    groups={'fit':fit,'unused':unused,'unused_unique_rgb':unique_unused}
    same(groups,report['group_indices'],'group memberships')
    assert report['sample_count']==60 and report['fit_sample_count']==20 and report['unused_sample_count']==40
    assert report['unused_unique_rgb_count']==35
    assert predictions['normalization_width_px']==1280
    assert predictions['coordinate_system']==read(SOURCE70/'reference/results/predictions.json')['coordinate_system']
    assert predictions['coordinate_system']=='continuous_top_left_image_edge_xy; pixel(i,j)_center=(i+0.5,j+0.5)'
    assert provenance['normalization']==original_experiment['label_normalization']
    assert provenance['image_only_model_boundary']==original_experiment['model_inputs']

    aggregate={}
    calculated={}
    cross_device={}
    expected_paths={'baseline':('reference/results/final.pt','reference/results/predictions.json',2000),
                    'control':('results/control/final.pt','results/control/predictions.json',4000),
                    'lower_lr':('results/lower_lr/final.pt','results/lower_lr/predictions.json',4000)}
    for name,(checkpoint_path,original_prediction_path,step) in expected_paths.items():
        predicted=predictions['models'][name]
        item=report['models'][name]
        assert predicted['source_step']==item['source_step']==step
        assert predicted['checkpoint_sha256']==item['checkpoint_sha256']==source70_hashes[checkpoint_path]
        assert item['checkpoint_relative_path']==checkpoint_path
        assert [row['sample_id'] for row in predicted['rows']]==[row['sample_id'] for row in rows]
        xy=np.asarray([row['pixel_xy'] for row in predicted['rows']],dtype=np.float64)
        assert xy.shape==(60,32,2) and np.isfinite(xy).all()
        assert np.array_equal(xy,(xy/1280.0).astype(np.float32).astype(np.float64)*1280.0)
        calculated[name]=xy
        aggregate[name]={}
        for group,indices in groups.items():
            measurement=measures(xy,truth,indices,rows,names)
            same(measurement,item['subsets'][group],name+'/'+group)
            aggregate[name][group]={**stats(np.linalg.norm(xy[indices]-truth[indices],axis=2),True),
                                     'sample_count':len(indices),'grouped_metrics':measurement['grouped_metrics'],
                                     'worst_observation':measurement['worst_observation']}
        fit_summary=aggregate[name]['fit']
        outcome=bool(fit_summary['mean_error_px']<=2.0 and fit_summary['max_error_px']<=8.0)
        assert outcome is False and item['cpu_fit_goal_met']==item['native_fit_goal_met']==outcome
        assert item['optimizer_updates']==0 and item['model_and_adam_state_unchanged'] is True
        assert item['source_checkpoint_memory_unchanged'] is True
        for key in ('model_state_readback','adam_state_readback'):
            receipt=item[key]
            assert receipt['all_values_within_tolerance'] is True
            assert receipt['atol']==receipt['rtol']==receipt['max_absolute_tensor_difference']==0.0
        assert item['frozen_numerical_state_sha256']==report['source_checkpoints'][name]['frozen_numerical_state_sha256']
        source_pred=read(SOURCE70/original_prediction_path)
        assert [row['sample_id'] for row in source_pred['rows']]==[rows[i]['sample_id'] for i in fit]
        source_xy=np.asarray([row['pixel_xy'] for row in source_pred['rows']],dtype=np.float64)
        gap=xy[fit]-source_xy
        compare={'maximum_absolute_coordinate_difference_px':float(np.max(np.abs(gap))),
                 'maximum_joint_euclidean_difference_px':float(np.linalg.norm(gap,axis=2).max()),
                 'mean_joint_euclidean_difference_px':float(np.linalg.norm(gap,axis=2).mean())}
        for key,value in compare.items():same(value,item['cross_device_readback'][key],name+'/CPU CUDA/'+key)
        assert item['cross_device_readback']['original_saved_predictions_used_as_unused_predictions'] is False
        cross_device[name]=compare
        native=native_verification['baseline'] if name=='baseline' else native_verification['branches'][name]
        same(native['fit_metrics'],item['native_fit_metrics'],name+'/native metrics')
    for name in ('control','lower_lr'):
        for group,indices in groups.items():
            a=np.linalg.norm(calculated['baseline'][indices]-truth[indices],axis=2)
            b=np.linalg.norm(calculated[name][indices]-truth[indices],axis=2)
            difference=b-a
            compare={'improved_joint_observations':int((difference<0).sum()),
                     'worsened_joint_observations':int((difference>0).sum()),
                     'equal_joint_observations':int((difference==0).sum()),
                     'mean_error_change_px':float(b.mean()-a.mean()),
                     'maximum_error_change_px':float(b.max()-a.max())}
            same(compare,report['comparisons_to_baseline'][name][group],name+'/'+group+'/change')

    evaluate_tree=ast.parse((PACKAGE/'dm71_evaluate.py').read_text())
    dataset_tree=ast.parse((PACKAGE/'dm71_dataset.py').read_text())
    forbidden=[]
    for tree in (evaluate_tree,dataset_tree):
        for node in ast.walk(tree):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr in ('step','backward','zero_grad'):
                forbidden.append((node.func.attr,node.lineno))
    assert forbidden==[],forbidden
    assert all(sha(SOURCE70/name)==value for name,value in source70_hashes.items())
    assert all(sha(PACKAGE/name)==value for name,value in files_before.items())
    record={
        'schema':'dancemotion.step71.independent_cpu_evaluation_audit.v1',
        'status':'STEP71_FROZEN_CPU_EVALUATION_INDEPENDENTLY_AUDITED',
        'scope':'Independent source/PNG/annotation/Catalog ID/tensor/metric audit from emitted CPU predictions. No evaluation implementation imported; no Torch import, model forward, optimizer update, or original source mutation by this audit.',
        'numpy_version':np.__version__,'pillow_version':PIL.__version__,
        'source_step67_archive_sha256':sha(ZIP67),'source_step70_archive_sha256':sha(ZIP70),
        'bound_input_artifacts_sha256':files_before,
        'original_step70_files_checked_against_returned_archive':len(source70_hashes),
        'all_original_step70_files_unchanged':True,
        'png_files_exactly_bound_to_original_source':60,
        'catalog_observation_id_associations_checked':60,
        'native_32_joint_target_arrays_checked':60,
        'original_fit_metadata_png_order_and_tensors_preserved':True,
        'native_coordinate_scale_and_joint_order_verified':True,
        'normalized_rgb_cross_device_difference':normalized_rgb_cross_device,
        'fit_unused_exact_png_rgb_target_overlap':False,
        'unused_duplicate_groups_have_identical_native_targets':True,
        'all_sixty_primary_candidates_retained':True,
        'subset_counts':{group:len(indices) for group,indices in groups.items()},
        'numeric_and_identity_values_compared':COMPARE_COUNT,
        'maximum_recomputed_float_difference':MAX_FLOAT_DIFFERENCE,
        'metric_comparison_tolerance':{'absolute':1e-10,'relative':1e-12},
        'recomputed_summaries':aggregate,
        'recomputed_cpu_cuda_fit_differences':cross_device,
        'no_step_backward_or_zero_grad_calls_in_evaluation_sources':True,
        'frozen_state_and_zero_update_receipts_consistent':True,
        'original_fit_failures_preserved':True,
        'same_source_family_limitation_preserved':True,
        'independent_generalization_claimed':False,
        'checkpoint_selected_or_promoted':False,
        'material_issues':[],
        'script_sha256':sha(Path(__file__)),
    }
    with (OUTPUT/'independent_evaluation_audit.json').open('x',encoding='utf-8') as stream:
        json.dump(record,stream,sort_keys=True,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps({k:record[k] for k in ('status','png_files_exactly_bound_to_original_source','original_step70_files_checked_against_returned_archive','subset_counts','numeric_and_identity_values_compared','maximum_recomputed_float_difference')},indent=2))


if __name__=='__main__':
    main()
