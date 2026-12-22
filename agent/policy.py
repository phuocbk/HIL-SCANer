"""Python 3.6+ runtime. NumPy CPU works without PyTorch or SCANeR."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with open(str(path), 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class Policy:
    def __init__(self, model='hacf', backend='numpy', device='cpu'):
        if model not in ('hacf', 'hdsac', 'straight'):
            raise ValueError('model must be hacf, hdsac or straight')
        if backend not in ('numpy', 'torch'):
            raise ValueError('backend must be numpy or torch')
        if backend == 'numpy' and device != 'cpu':
            raise ValueError('NumPy backend supports CPU only')
        self.backend, self.device = backend, device
        directory = ROOT / 'models' / model
        with open(str(directory / 'manifest.json'), encoding='utf-8') as handle:
            self.manifest = json.load(handle)
        weights = directory / 'actor.npz'
        if sha256(weights) != self.manifest['actor_sha256']:
            raise ValueError('Actor checksum mismatch')
        with np.load(str(weights), allow_pickle=False) as archive:
            self.arrays = {key: archive[key].copy() for key in archive.files}
        self.state_dim = int(self.manifest['state_dim'])
        self.low = np.asarray(self.manifest['action_low'], dtype=np.float32)
        self.high = np.asarray(self.manifest['action_high'], dtype=np.float32)
        if backend == 'torch':
            import torch
            from torch import nn
            self.torch = torch
            if device == 'cuda' and not torch.cuda.is_available():
                raise RuntimeError('CUDA is unavailable in this PyTorch installation')
            hidden = int(self.manifest['hidden_dim'])
            self.network = nn.Sequential(
                nn.Linear(self.state_dim, hidden), nn.GELU(),
                nn.Linear(hidden, hidden), nn.GELU(),
                nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 4))
            self.network.load_state_dict({
                '{}.{}'.format(i, part): torch.from_numpy(self.arrays['{}.{}'.format(i, part)])
                for i in (0, 2, 4, 6) for part in ('weight', 'bias')})
            self.network.to(device).eval()
            self.tlow = torch.tensor(self.low, device=device)
            self.thigh = torch.tensor(self.high, device=device)

    def act(self, observation):
        state = np.asarray(observation, dtype=np.float32)
        if state.shape != (self.state_dim,) or not np.isfinite(state).all():
            raise ValueError('Expected {} finite observation values'.format(self.state_dim))
        if self.backend == 'torch':
            torch = self.torch
            with torch.no_grad():
                tensor = torch.from_numpy(state[None]).to(self.device)
                unit = torch.tanh(self.network(tensor)[0, :2])
                action = unit * torch.where(unit >= 0, self.thigh, -self.tlow)
                action = action.cpu().numpy()
        else:
            value = state
            for index in (0, 2, 4, 6):
                value = np.dot(self.arrays['{}.weight'.format(index)], value) + self.arrays['{}.bias'.format(index)]
                if index != 6:
                    # Exact-erf GELU, as used by nn.GELU() in the source actor.
                    erf = np.asarray([math.erf(float(x) / math.sqrt(2.0)) for x in value], dtype=np.float32)
                    value = value * np.float32(0.5) * (np.float32(1.0) + erf)
            unit = np.tanh(value[:2])
            action = unit * np.where(unit >= 0, self.high, -self.low)
        if not np.isfinite(action).all():
            raise RuntimeError('Non-finite actor output')
        return np.asarray(action, dtype=np.float32)

    def synchronize(self):
        if self.backend == 'torch' and self.device == 'cuda':
            self.torch.cuda.synchronize()
