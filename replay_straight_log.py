#!/usr/bin/env python3
"""Feed recorded SCANeR observations through the straight Actor; no motor I/O."""
import argparse
import json
import os
import time

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(name, '1')
import numpy as np
from agent.policy import Policy, ROOT, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['numpy', 'torch'], default='numpy')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--all-episodes', action='store_true', help='Include interrupted episode 2 with offroad flags')
    parser.add_argument('--output', help='Save a new JSON result; refuses overwrite')
    args = parser.parse_args()
    if args.backend == 'torch':
        import torch
        torch.set_num_threads(1)
    policy = Policy('straight', args.backend, args.device)
    log_root = ROOT / 'logs' / 'straight'
    with open(str(log_root / 'provenance.json'), encoding='utf-8') as handle:
        provenance = json.load(handle)
    log_path = log_root / 'recorded_transitions.npz'
    if sha256(log_path) != provenance['exported_file_sha256']['recorded_transitions.npz']:
        raise ValueError('Recorded log checksum mismatch')
    with np.load(str(log_path), allow_pickle=False) as data:
        keep = np.ones(len(data['state']), dtype=bool) if args.all_episodes else data['episode_id'] == 1
        states = data['state'][keep]
        expected = data['deterministic_actor_action'][keep]
    actual, times = [], []
    for state in states:
        policy.synchronize()
        start = time.perf_counter()
        action = policy.act(state)
        policy.synchronize()
        times.append((time.perf_counter() - start) * 1000.)
        actual.append(action)
    actual = np.asarray(actual)
    error = float(np.max(np.abs(actual - expected)))
    if not np.allclose(actual, expected, atol=2e-5, rtol=2e-5):
        raise RuntimeError('Recorded-state inference mismatch: {}'.format(error))
    result = dict(status='pass', model='straight', backend=args.backend, device=args.device,
        source='recorded SCANeR observations, not live QCar sensors', frames=len(states),
        all_episodes=args.all_episodes, max_abs_error_to_frozen_actor_reference=error,
        output_actions=actual.tolist(), mean_inference_ms=float(np.mean(times)),
        note='Offline numerical replay only. Lane metrics belong to the source simulation, not this hardware run.')
    text = json.dumps(result, indent=2)
    if args.output:
        from pathlib import Path
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, 'x', encoding='utf-8') as handle:
            handle.write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
