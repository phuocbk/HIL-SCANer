#!/usr/bin/env python3
"""No dependencies; run before installing anything on the Jetson."""
import json
import platform
import sys
from pathlib import Path

result = dict(python=sys.version, machine=platform.machine(), platform=platform.platform())
release = Path('/etc/nv_tegra_release')
result['l4t'] = release.read_text().strip() if release.exists() else None
for library in ('numpy', 'torch'):
    try:
        module = __import__(library)
        result[library] = module.__version__
        if library == 'torch':
            result['cuda_available'] = module.cuda.is_available()
            result['cuda_version'] = module.version.cuda
            if module.cuda.is_available():
                result['gpu'] = module.cuda.get_device_name(0)
    except ImportError:
        result[library] = None
print(json.dumps(result, indent=2))
