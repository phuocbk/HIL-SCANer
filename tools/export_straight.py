"""Host-only: export the straight actor and an auditable real SCANeR log.

Run with --project /path/to/SCANeRstudio_2022 after export_models.py.
Source session has 40 completed AUTO transitions and a later interrupted
12-transition episode with an offroad flag. Preserve both, label separately.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from export_models import ROOT, definitions, write_json
from agent.policy import sha256, Policy

SESSION = 'hdsac_skills/straight_path100_phuoc10_smooth_v1/20260721_171217'
CHECKPOINT = 'hdsac_models/straight_path100_200deg_transfer/hdsac_straight_200deg.pt'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    args = parser.parse_args()
    project = args.project.resolve()
    session = project / SESSION
    metadata = json.loads((session / 'metadata.json').read_text(encoding='utf-8'))
    checkpoint = project / CHECKPOINT
    data = torch.load(str(checkpoint), map_location='cpu', weights_only=False)
    final_path = session / 'hdsac_online_latest.pt'
    final = torch.load(str(final_path), map_location='cpu', weights_only=False)
    if not all(torch.equal(value, final['actor'][key]) for key, value in data['actor'].items()):
        raise ValueError('Source actor differs from session final actor')
    if data['schema'] != 'hdsac_official_aligned_v1' or int(data['state_dim']) != 444:
        raise ValueError('Unsupported straight checkpoint')
    if not np.array_equal(data['action_low'], -data['action_high']):
        raise ValueError('Legacy scaling is only equivalent for symmetric bounds')
    if metadata['observation_schema']['name'] != 'path100':
        raise ValueError('Unsupported observation schema')
    with (session / 'online_training_metrics.csv').open(newline='') as handle:
        if list(csv.DictReader(handle)) or int(final['step']) != 0:
            raise ValueError('Unexpected optimizer updates; cannot assert unchanged session actor')
    with (session / 'episode_summary.csv').open(newline='') as handle:
        episode_summary = list(csv.DictReader(handle))
    completed = next(row for row in episode_summary if row['episode_id'] == '1')
    if completed['human_steps'] != '0' or completed['success'] != '1':
        raise ValueError('Expected a successful AUTO episode')
    chunks = sorted((session / 'chunks').glob('transitions_*.npz'))
    arrays = {}
    for chunk in chunks:
        with np.load(str(chunk), allow_pickle=False) as archive:
            for key in archive.files:
                arrays.setdefault(key, []).append(archive[key])
    arrays = {key: np.concatenate(values) for key, values in arrays.items()}
    stable = arrays['episode_id'] == 1
    if int(stable.sum()) != int(completed['steps']):
        raise ValueError('Episode summary/chunks row mismatch')
    for key in ('intervention', 'collision', 'offroad'):
        if np.any(arrays[key][stable]):
            raise ValueError('Selected episode has ' + key)
    if not arrays['goal_reached'][stable][-1] or not np.all(arrays['lidar_valid'][stable]):
        raise ValueError('Selected episode is incomplete or missing LiDAR')

    directory = ROOT / 'models' / 'straight'
    directory.mkdir(parents=True, exist_ok=True)
    weights = {key.replace('network.', ''): value.detach().cpu().numpy()
               for key, value in data['actor'].items()}
    np.savez_compressed(str(directory / 'actor.npz'), **weights)
    namespace = dict(torch=torch, nn=torch.nn, np=np, POLICY_LOG_STD_MIN=-5., POLICY_LOG_STD_MAX=1.)
    definitions(project / 'hdsac_official.py', {'mlp', 'OfficialActor'}, namespace)
    actor = namespace['OfficialActor'](444, hidden_dim=int(data['hidden_dim'])).eval()
    actor.load_state_dict(data['actor'])
    states = arrays['state'].astype(np.float32)
    with torch.no_grad():
        mean, _ = actor(torch.from_numpy(states))
        unit = torch.tanh(mean).numpy()
    expected = unit * np.where(unit >= 0, data['action_high'], -data['action_low'])
    np.savez_compressed(str(directory / 'verification.npz'), observations=states, actions=expected)
    manifest = dict(label='H-DSAC straight-driving transfer actor (200-degree SCANeR steering mapping)',
        selection='actor loaded by the retained phuoc10 straight session; identical to session final actor',
        state_dim=444, hidden_dim=int(data['hidden_dim']),
        action_low=np.asarray(data['action_low']).tolist(), action_high=np.asarray(data['action_high']).tolist(),
        action_order=['steering', 'acceleration'],
        action_scaling='symmetric_bounds_equivalent_linear_and_zero_centered',
        observation_schema=metadata['observation_schema'], activation='exact-erf GELU', deterministic=True,
        trainable_parameters=int(sum(value.size for value in weights.values())),
        dense_multiply_accumulates=int(sum(value.size for key, value in weights.items() if key.endswith('weight'))),
        uncompressed_parameter_bytes=int(sum(value.nbytes for value in weights.values())),
        actor_sha256=sha256(directory / 'actor.npz'), verification_sha256=sha256(directory / 'verification.npz'),
        training_frequency_hz=metadata['frequency_hz'], training_control_mapping=metadata['control_mapping'],
        source=dict(checkpoint=CHECKPOINT, checkpoint_sha256=sha256(checkpoint),
                    session=SESSION, session_final_checkpoint_sha256=sha256(final_path),
                    final_actor_identical=True, session_optimizer_updates=0,
                    checkpoint_action_scaling_field=data.get('action_scaling'),
                    recorded_policy_deterministic=metadata['agent']['deterministic'],
                    actor_source_sha256=sha256(project / 'hdsac_official.py')),
        runtime_scope='frozen deterministic mean actor; recorded session used stochastic actions',
        target_hardware_tested=False)
    write_json(directory / 'manifest.json', manifest)
    torch.set_num_threads(1)
    errors = {}
    for backend in ('numpy', 'torch'):
        actual = np.stack([Policy('straight', backend).act(state) for state in states])
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
        errors[backend] = float(np.max(np.abs(actual - expected)))
    write_json(ROOT / 'examples' / 'straight_observation.json', states[0].tolist())
    logs = ROOT / 'logs' / 'straight'
    logs.mkdir(parents=True, exist_ok=True)
    # Keep numeric telemetry and model inputs; omit local/network file paths.
    numeric = ['state', 'next_state', 'agent_action', 'executed_action', 'effective_action',
               'intervention', 'episode_id', 'episode_step', 'done', 'terminated', 'truncated',
               'collision', 'offroad', 'goal_reached', 'timestamp', 'lidar_valid', 'map_progress_m']
    np.savez_compressed(str(logs / 'recorded_transitions.npz'), **{key:arrays[key] for key in numeric},
                        deterministic_actor_action=expected, terminal_reason=arrays['terminal_reason'])
    headers = ['episode_id', 'episode_step', 'wall_time_relative_sec', 'speed_kmh', 'lane_gap_m',
               'next_lane_gap_m', 'road_heading_error_deg', 'steering_feedback_training_rad',
               'recorded_agent_steering', 'recorded_agent_acceleration', 'executed_steering',
               'executed_acceleration', 'deterministic_actor_steering', 'deterministic_actor_acceleration',
               'intervention', 'collision', 'offroad', 'goal_reached', 'lidar_valid', 'terminal_reason']
    rows = []
    for i, state in enumerate(states):
        rows.append([int(arrays['episode_id'][i]), int(arrays['episode_step'][i]),
                     float(arrays['timestamp'][i] - arrays['timestamp'][0]),
                     float(state[0]) * 100., float(state[1]) * 5., float(arrays['next_state'][i, 1]) * 5.,
                     float(state[2]) * 180., float(state[3]) * metadata['control_mapping']['agent_steering_full_scale_rad'],
                     *[float(v) for v in arrays['agent_action'][i]],
                     *[float(v) for v in arrays['executed_action'][i]],
                     *[float(v) for v in expected[i]],
                     *[int(arrays[key][i]) for key in ('intervention', 'collision', 'offroad', 'goal_reached', 'lidar_valid')],
                     str(arrays['terminal_reason'][i])])
    for name, selected in [('session_all.csv', np.ones(len(states), dtype=bool)), ('episode_001_straight.csv', stable)]:
        with (logs / name).open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(headers)
            writer.writerows(row for row, keep in zip(rows, selected) if keep)
    audit = []
    for episode in np.unique(arrays['episode_id']):
        selected = arrays['episode_id'] == episode
        # 40 pre-action states + final next-state, without double-counting interior states.
        trajectory = np.vstack([states[selected], arrays['next_state'][selected][-1]])
        audit.append(dict(episode_id=int(episode), transitions=int(selected.sum()),
            trajectory_state_count=len(trajectory),
            max_abs_lane_gap_m=float(np.max(np.abs(trajectory[:, 1]))) * 5.,
            rmse_lane_gap_m=float(np.sqrt(np.mean((trajectory[:, 1].astype(np.float64) * 5.) ** 2))),
            max_abs_road_heading_error_deg=float(np.max(np.abs(trajectory[:, 2]))) * 180.,
            human_interventions=int(arrays['intervention'][selected].sum()),
            collision_flag_rows=int(arrays['collision'][selected].sum()),
            offroad_flag_rows=int(arrays['offroad'][selected].sum()),
            goal_reached=bool(np.any(arrays['goal_reached'][selected])),
            terminal_reason=str(arrays['terminal_reason'][selected][-1])))
    provenance = dict(source_session=SESSION, source_checkpoint=CHECKPOINT,
        exported_file_sha256={name:sha256(logs / name) for name in
            ('recorded_transitions.npz', 'session_all.csv', 'episode_001_straight.csv')},
        checkpoint_sha256=sha256(checkpoint),
        chunk_sources=[dict(path=str(f.relative_to(project)).replace('\\', '/'), sha256=sha256(f)) for f in chunks],
        metadata_sha256=sha256(session / 'metadata.json'),
        episode_summary_sha256=sha256(session / 'episode_summary.csv'),
        nominal_frequency_hz=metadata['frequency_hz'], completed_episode_summary=completed,
        simulation_only=True, real_hardware_tested=False, session_online_training_configured=True,
        actual_session_optimizer_updates=0, final_actor_matches_loaded_actor=True,
        recorded_actions='stochastic actor, then collector limits/speed cap; do not expect equality to deterministic mean',
        exported_policy='deterministic mean actor',
        lane_metrics='40 pre-action states + last next-state for episode 1; distances are full-size simulation meters',
        source_session_audit=audit,
        caveat='Episode 1 was selected for a successful straight reference. Episode 2 is incomplete and has offroad flags; full session retained.',
        route=metadata['route'], observation_schema=metadata['observation_schema'],
        control_mapping=metadata['control_mapping'],
        maximum_simulation_speed_kmh=metadata['agent']['max_speed_kmh'],
        maximum_simulation_throttle=metadata['agent']['control_max_throttle'])
    write_json(logs / 'provenance.json', provenance)
    write_json(ROOT / 'validation' / 'straight_export_verification.json',
        dict(status='pass', cases=len(states), max_abs_action_error=errors, torch=torch.__version__,
             platform=sys.platform, target_hardware_tested=False, source='recorded real SCANeR observations',
             note='numerical inference equivalence, not a closed-loop driving test'))
    print(json.dumps(dict(action_errors=errors, session_audit=audit), indent=2))


if __name__ == '__main__':
    main()
