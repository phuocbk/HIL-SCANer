#!/usr/bin/env python3
"""Inference/verification only: this program never sends motor commands."""
import argparse
import json
import os
import platform
import sys
import time

# Set before importing NumPy to keep small single-sample matmuls predictable.
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(name, '1')
import numpy as np
from agent.policy import Policy, ROOT, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['inspect', 'self-test', 'infer', 'benchmark'])
    parser.add_argument('--model', choices=['hacf', 'hdsac', 'straight'], default='hacf')
    parser.add_argument('--backend', choices=['numpy', 'torch'], default='numpy')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--input', help='JSON array with exactly 444 normalized observation values')
    parser.add_argument('--iterations', type=int, default=1000)
    parser.add_argument('--warmup', type=int, default=100)
    parser.add_argument('--output', help='Save a new JSON result; refuses to overwrite')
    args = parser.parse_args()
    if args.iterations <= 0 or args.warmup < 0:
        parser.error('iterations must be positive and warmup must be nonnegative')
    if args.backend == 'torch':
        import torch
        torch.set_num_threads(1)
    policy = Policy(args.model, args.backend, args.device)
    verification = ROOT / 'models' / args.model / 'verification.npz'
    if sha256(verification) != policy.manifest['verification_sha256']:
        raise ValueError('Verification fixture checksum mismatch')
    with np.load(str(verification), allow_pickle=False) as data:
        observations, expected = data['observations'], data['actions']
    if args.command == 'inspect':
        result = policy.manifest
    elif args.command == 'self-test':
        actual = np.stack([policy.act(obs) for obs in observations])
        error = float(np.max(np.abs(actual - expected)))
        if not np.allclose(actual, expected, atol=2e-5, rtol=2e-5):
            raise RuntimeError('Reference-action mismatch: {}'.format(error))
        result = dict(status='pass', model=args.model, backend=args.backend,
                      device=args.device, cases=len(actual), max_abs_error=error)
    elif args.command == 'infer':
        if not args.input:
            parser.error('infer requires --input')
        with open(args.input, encoding='utf-8') as handle:
            obs = json.load(handle)
        result = dict(action=policy.act(obs).tolist(), action_order=['steering', 'acceleration'],
                      units='SCANeR policy action; requires calibrated QCar mapping')
    else:
        for i in range(args.warmup):
            policy.act(observations[i % len(observations)])
        policy.synchronize()
        timings = []
        for i in range(args.iterations):
            policy.synchronize()
            start = time.perf_counter()
            policy.act(observations[i % len(observations)])
            policy.synchronize()
            timings.append((time.perf_counter() - start) * 1000)
        result = dict(model=args.model, backend=args.backend, device=args.device,
                      iterations=args.iterations, warmup=args.warmup,
                      latency_ms=dict(mean=float(np.mean(timings)), median=float(np.median(timings)),
                          p95=float(np.percentile(timings, 95)), p99=float(np.percentile(timings, 99)),
                          maximum=float(max(timings))),
                      measurement='batch-1 actor + input checks + host/device copies; excludes sensors/preprocessing/actuation',
                      platform=platform.platform(), machine=platform.machine(), python=sys.version,
                      numpy=np.__version__, actor_sha256=policy.manifest['actor_sha256'])
        try:
            import resource
            result['peak_process_rss_native_units'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            result['rss_units'] = 'KiB on Linux; includes Python and libraries'
        except ImportError:
            pass
        if args.backend == 'torch':
            result['torch'] = policy.torch.__version__
    serialized = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        from pathlib import Path
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, 'x', encoding='utf-8') as handle:
            handle.write(serialized + '\n')
    print(serialized)


if __name__ == '__main__':
    main()
