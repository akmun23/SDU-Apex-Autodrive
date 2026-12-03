"""Conservative identity for an optional omission of exact prepared scouts.

Identical identities do not imply identical CPU-limited IPOPT outcomes.
They only identify repeated prepared problems under the same recorded policy.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np

# Linux loader overrides apply at launch. OpenCV later mutates
# LD_LIBRARY_PATH during import; snapshot before our imports reach it.
_STARTUP_LOADER_OVERRIDE = any(os.environ.get(k) for k in (
    'LD_LIBRARY_PATH', 'LD_PRELOAD', 'LD_AUDIT'))


@lru_cache(maxsize=128)
def _binary_sha(path, size, mtime_ns):
    # Size and mtime invalidate the in-process cache after a wheel update.
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def native_backend_identity(casadi):
    """Identify the bundled Linux backend, or decline omission on an unknown install."""
    if (platform.system() != 'Linux' or _STARTUP_LOADER_OVERRIDE or
            os.environ.get('CASADIPATH')):
        return None
    # IPOPT may read CWD options in addition to the dictionary we hash.
    # Preserve that behavior but do not omit work on an unknown policy.
    option_file = Path('ipopt.opt')
    if option_file.exists() or option_file.is_symlink():
        return None
    backend_path = getattr(getattr(casadi, 'GlobalOptions', None), 'getCasadiPath', None)
    if backend_path is None:
        return None
    directory = Path(casadi.__file__).resolve().parent
    if Path(backend_path()).resolve() != directory:
        return None
    required = ('libcasadi.so', 'libcasadi_nlpsol_ipopt.so', 'libipopt.so',
                'libcoinmumps.so', 'libcoinmetis.so', 'libcasadi-tp-openblas.so', 'libz.so.1')
    if not all((directory / name).is_file() for name in required):
        return None
    prefixes = required + ('libgfortran-', 'libquadmath-')
    paths = sorted(p for p in directory.iterdir() if p.name.startswith(prefixes) and p.is_file())
    artifacts = {}
    for p in paths:
        resolved = p.resolve()
        stat = resolved.stat()
        artifacts[p.name] = _binary_sha(resolved, stat.st_size, stat.st_mtime_ns)
    return dict(casadi_version=casadi.__version__, libc=platform.libc_ver(), libraries=artifacts)


def prepared_fingerprint(states, controls, state_scales, control_scales, grid, map_path, *, policy):
    """Fingerprint actual post-conditioning inputs, not seed provenance or method labels."""
    digest = hashlib.sha256(b'sdu-prepared-command-scout/v1\0')

    def metadata(value):
        digest.update(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                 allow_nan=False).encode())
        digest.update(b'\0')

    def array(value):
        canonical = np.asarray(value, dtype='<f8', order='C')
        if not np.isfinite(canonical).all():
            raise ValueError('nonfinite prepared command scout')
        metadata(canonical.shape)
        digest.update(canonical.tobytes(order='C'))

    source_dir = Path(__file__).parent
    map_path = Path(map_path)
    metadata(dict(policy=policy, coding={name: hashlib.sha256(
        (source_dir/name).read_bytes()).hexdigest() for name in (
            'command_ocp.py', 'optimizer_solver.py', 'map_track.py', 'path_frame.py',
            'plant_library.py', 'scout_dedup.py')},
        raster=hashlib.sha256(map_path.read_bytes()).hexdigest(),
        yaml=(hashlib.sha256(map_path.with_suffix('.yaml').read_bytes()).hexdigest()
              if map_path.with_suffix('.yaml').exists() else None),
        machine=platform.machine(), numpy=np.__version__,
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
        threading={k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OMP_DYNAMIC',
            'OPENBLAS_NUM_THREADS', 'OPENBLAS_CORETYPE', 'OPENBLAS_DYNAMIC', 'GOTO_NUM_THREADS',
            'MKL_NUM_THREADS', 'MKL_DYNAMIC', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')}))
    array(states)
    array(controls)
    array(state_scales)
    array(control_scales)
    array(states / state_scales[:, None])
    array(controls / control_scales[:, None])
    # Include the exact evaluated map grid as well as file provenance.
    array([grid.resolution, grid.yaw, *grid.origin])
    array(grid.clearance)
    return digest.hexdigest()
