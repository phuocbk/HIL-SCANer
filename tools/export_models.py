"""Host-only exporter; run with Python 3.9+, NumPy and PyTorch.

Reads local trusted SCANeR checkpoints; never changes the training project.
The two fixed evaluation manifests select retained step-6000 weights, not a
claim that these are the best-performing or real-vehicle-validated weights.
"""
import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent.policy import Policy, sha256
from agent.observation import path100, lidar_bins


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


class NoAnnotations(ast.NodeTransformer):
    def visit_FunctionDef(self, node):
        node.returns = None
        for argument in node.args.args + node.args.kwonlyargs:
            argument.annotation = None
        self.generic_visit(node)
        return node

    def visit_AnnAssign(self, node):
        return ast.copy_location(ast.Assign(targets=[node.target], value=node.value), node)


def definitions(path, names, namespace):
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    selected = [node for node in tree.body if getattr(node, 'name', None) in names]
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)] + selected, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), namespace)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    args = parser.parse_args()
    project = args.project.resolve()
    actor_source = project / 'hdsac_official.py'
    obs_source = project / 'collect_hdsac_score_eval.py'
    actor_ns = dict(nn=torch.nn, torch=torch, np=np, POLICY_LOG_STD_MIN=-5., POLICY_LOG_STD_MAX=1.)
    definitions(actor_source, {'mlp', 'OfficialActor'}, actor_ns)
    # Use the actual original act/scaling methods as the numerical reference.
    tree = ast.parse(actor_source.read_text(encoding='utf-8-sig'))
    original_class = next(node for node in tree.body if getattr(node, 'name', '') == 'OfficialHDSACLearner')
    methods = [node for node in original_class.body if getattr(node, 'name', '') in ('act', '_scale_action')]
    reference_class = ast.ClassDef(name='Reference', bases=[], keywords=[], body=methods, decorator_list=[])
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), reference_class], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(actor_source), 'exec'), actor_ns)

    obs_ns = dict(math=math, np=np, csv=csv, Path=Path, se=SimpleNamespace(MAX_STEER_RAD=3.490658504))
    nodes = definitions(obs_source, {'ScenarioPolylineRoute', 'observation', 'lidar_ranges'}, obs_ns)
    route_node = next(node for node in nodes if getattr(node, 'name', '') == 'ScenarioPolylineRoute')
    stripped = NoAnnotations().visit(route_node)
    text = '# Route geometry extracted from collect_hdsac_score_eval.py; annotations removed for Python 3.6.\nimport math\nfrom pathlib import Path\nimport numpy as np\n\n'
    text += ast.unparse(ast.fix_missing_locations(stripped)) + '\n'
    (ROOT / 'agent' / 'route.py').write_text(text, encoding='utf-8')
    from agent.route import ScenarioPolylineRoute

    selections = {
        'hacf': ('HACF / RM36 threshold30 sticky history', 'AUTO_EVAL_COMPARISON/results/rm36_sweeps/20261201_003129_128232/manifest.json'),
        'hdsac': ('H-DSAC baseline', 'AUTO_EVAL_COMPARISON/results/hdsac_sweeps/repeated_20261201_121721_281446/manifest.json')}
    report = dict(status='pass', device='cpu', platform=sys.platform, torch=torch.__version__,
                  numpy=np.__version__, target_hardware_tested=False, models={})
    torch.set_num_threads(1)
    for model, (label, manifest_relative) in selections.items():
        evaluation = json.loads((project / manifest_relative).read_text(encoding='utf-8'))
        task = next(t for t in evaluation['tasks'] if t['training_steps'] == 6000)
        # Existing manifests refer to the old network share; map only the project-relative tail.
        relative = task['checkpoint'].replace('\\', '/').split('/SCANeRstudio_2022/', 1)[1]
        checkpoint = project / relative
        if sha256(checkpoint) != task['checkpoint_sha256']:
            raise ValueError('Source checkpoint hash mismatch: ' + relative)
        data = torch.load(str(checkpoint), map_location='cpu', weights_only=False)
        if data['schema'] != 'hdsac_official_aligned_v1' or data['action_scaling'] != 'zero_centered_piecewise_v1':
            raise ValueError('Unexpected checkpoint schema/scaling')
        metadata = json.loads((checkpoint.parent / 'metadata.json').read_text(encoding='utf-8'))
        if metadata['observation_schema']['name'] != 'path100' or data['state_dim'] != 444:
            raise ValueError('Only path100 444-value inputs are supported')
        directory = ROOT / 'models' / model
        directory.mkdir(parents=True, exist_ok=True)
        arrays = {key.replace('network.', ''): value.detach().cpu().numpy()
                  for key, value in data['actor'].items()}
        np.savez_compressed(str(directory / 'actor.npz'), **arrays)
        size = sum(value.size for value in arrays.values())
        manifest = dict(label=label, selection='retained step-6000 checkpoint from existing evaluation manifest; not selected by performance',
                        state_dim=int(data['state_dim']), hidden_dim=int(data['hidden_dim']),
                        action_low=np.asarray(data['action_low']).tolist(), action_high=np.asarray(data['action_high']).tolist(),
                        action_order=['steering', 'acceleration'], action_scaling=data['action_scaling'],
                        observation_schema=metadata['observation_schema'],
                        activation='exact-erf GELU', deterministic=True, trainable_parameters=int(size),
                        dense_multiply_accumulates=int(sum(value.size for key, value in arrays.items() if key.endswith('weight'))),
                        uncompressed_parameter_bytes=int(sum(value.nbytes for value in arrays.values())),
                        actor_sha256=sha256(directory / 'actor.npz'),
                        training_frequency_hz=metadata['frequency_hz'], training_control_mapping=metadata['control_mapping'],
                        source=dict(checkpoint=relative, checkpoint_sha256=sha256(checkpoint),
                                    evaluation_manifest=manifest_relative, training_steps=6000,
                                    optimizer_updates=int(data['step']),
                                    actor_source_sha256=sha256(actor_source), observation_source_sha256=sha256(obs_source)),
                        runtime_scope='frozen actor; no training or HUMAN replay filtering',
                        target_hardware_tested=False)
        write_json(directory / 'manifest.json', manifest)
        actor = actor_ns['OfficialActor'](data['state_dim'], hidden_dim=data['hidden_dim'])
        actor.load_state_dict(data['actor'])
        actor.eval()
        reference = actor_ns['Reference']()
        reference.actor, reference.device = actor, torch.device('cpu')
        reference.action_low, reference.action_high = np.asarray(data['action_low']), np.asarray(data['action_high'])
        rng = np.random.RandomState(7)
        observations = [np.zeros(444, dtype=np.float32)]
        observations.extend(rng.uniform(-1, 1, (64, 444)).astype(np.float32))
        # Compare copied geometry + portable preprocessing against original functions.
        original_route = obs_ns['ScenarioPolylineRoute'](metadata['route']['waypoints'])
        portable_route = ScenarioPolylineRoute(metadata['route']['waypoints'])
        angles = np.linspace(-math.pi, math.pi, 480, endpoint=False)
        distances = rng.uniform(0.5, 80, 480)
        lidar_file = directory / '_export_lidar.csv'
        with lidar_file.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(['hit', 'distance', 'hAngleSensor'])
            writer.writerows(zip(np.ones(480, dtype=int), distances, angles))
        preprocessing_error = 0.
        try:
            bins, valid = lidar_bins(angles, distances)
            original_bins, original_valid = obs_ns['lidar_ranges'](lidar_file)
            np.testing.assert_array_equal(bins, original_bins)
            assert valid and original_valid
            for index in (0, 4, 10, 16, 22):
                x, y = original_route.xy[index]
                heading = math.atan2(*original_route.tangent[index][::-1]) + 0.05
                state = dict(pos_x=float(x + .1), pos_y=float(y + .2), heading=heading,
                             speed_x=2.0, steer=.15)
                original, _ = obs_ns['observation'](state, original_route, 49.9, 8., lidar_file,
                    policy_goal_mode='masked', observation_schema='path100', local_path_count=100,
                    local_path_horizon_m=50., steering_full_scale_rad=metadata['control_mapping']['agent_steering_full_scale_rad'])
                lane_gap, _, road_angle, _, _ = portable_route.live_values(state['pos_x'], state['pos_y'], heading)
                local_path = portable_route.local_path_points(state['pos_x'], state['pos_y'], heading, 100, 50.)
                portable = path100(2., lane_gap, road_angle, .15, bins, local_path,
                                  metadata['control_mapping']['agent_steering_full_scale_rad'])
                np.testing.assert_allclose(portable, original, atol=1e-7, rtol=1e-7)
                preprocessing_error = max(preprocessing_error, float(np.max(np.abs(original - portable))))
                observations.append(original)
        finally:
            lidar_file.unlink()
        observations = np.asarray(observations, dtype=np.float32)
        actions = np.stack([reference.act(obs, deterministic=True) for obs in observations])
        np.savez_compressed(str(directory / 'verification.npz'), observations=observations, actions=actions)
        # Reference data are explicitly synthetic tests, not recorded vehicle performance.
        errors = {}
        for backend in ('numpy', 'torch'):
            policy = Policy(model, backend)
            actual = np.stack([policy.act(obs) for obs in observations])
            np.testing.assert_allclose(actual, actions, atol=2e-5, rtol=2e-5)
            errors[backend] = float(np.max(np.abs(actual - actions)))
        manifest['verification_sha256'] = sha256(directory / 'verification.npz')
        write_json(directory / 'manifest.json', manifest)
        report['models'][model] = dict(cases=len(observations), max_abs_action_error=errors,
            preprocessing_max_abs_error=preprocessing_error,
            fixtures='zero + 64 random normalized vectors + 5 synthetic route/LiDAR states',
            source_checkpoint_sha256=sha256(checkpoint))
        write_json(ROOT / 'examples' / (model + '_observation.json'), observations[-1].tolist())
    write_json(ROOT / 'validation' / 'export_verification.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
