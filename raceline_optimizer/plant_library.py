"""Build and load the production MPC vehicle plant through its C ABI."""
from __future__ import annotations

import ctypes as C
import hashlib
import os
from pathlib import Path
import subprocess


SOURCE_PLANT_STATE_SIZE = 26  # Must match UNITY_SOURCE_PLANT_STATE_SIZE in unity_source_plant_c.h.


def production_command_library(repo: Path, build: Path):
    """Build the native plant and literal prefix ABI and return its path and source digest."""
    repo, build = Path(repo).resolve(), Path(build).resolve()
    files = [repo/'f1tenth_mpc/src/unity_source_plant.cpp',
             repo/'f1tenth_mpc/src/unity_source_plant_c.cpp',
             repo/'f1tenth_mpc/include/unity_source_plant.hpp',
             repo/'f1tenth_mpc/include/unity_source_plant_c.h',
             Path(__file__).with_name('optimizer_kernel.cpp')]
    compiler = subprocess.check_output(['g++', '--version'])
    digest = hashlib.sha256(compiler+b'-O3 -ffp-contract=off')
    for path in files: digest.update(path.read_bytes())
    build.mkdir(parents=True, exist_ok=True)
    library = build/f'optimizer_{digest.hexdigest()[:20]}.so'
    if not library.exists():
        temporary = library.with_suffix(f'.{os.getpid()}.tmp.so')
        subprocess.run(['g++', '-std=c++17', '-O3', '-DNDEBUG',
            '-ffp-contract=off', '-shared', '-fPIC',
            '-I'+str(repo/'f1tenth_mpc/include'),
            str(files[0]), str(files[1]), str(files[4]), '-o', str(temporary)], check=True)
        os.replace(temporary, library)
    return library, digest.hexdigest()


class _CInput(C.Structure):
    # Exact field order and dimensions from UnitySourcePlantInputC in
    # unity_source_plant_c.h. Truncating state shifts every following member.
    _fields_=[('state',C.c_double*SOURCE_PLANT_STATE_SIZE),
              ('wheel_rotation_angle_rad',C.c_double*4),
              ('steering_target_rad',C.c_double),
              ('throttle_normalized',C.c_double),
              ('suspension_history_initialized',C.c_int)]


class _COutput(C.Structure):
    # Exact UnitySourcePlantOutputC layout. The C function writes the complete
    # structure even when the replay consumes only some fields.
    _fields_=[('state',C.c_double*SOURCE_PLANT_STATE_SIZE),
              ('integrated_body_forward_displacement_m',C.c_double),
              ('integrated_body_lateral_displacement_m',C.c_double),
              ('integrated_yaw_delta_rad',C.c_double),
              ('wheel_rotation_angle_rad',C.c_double*4),
              ('suspension_history_initialized',C.c_int),
              ('longitudinal_slip',C.c_double*4),
              ('maximum_positive_longitudinal_slip',C.c_double*4),
              ('maximum_grip_loss',C.c_double*4),
              ('lateral_slip',C.c_double*4),
              ('normal_load_n',C.c_double*4),
              ('suspension_force_n',C.c_double*4),
              ('suspension_jounce_rate_mps',C.c_double*4),
              ('tire_longitudinal_force_n',C.c_double*4),
              ('tire_lateral_force_n',C.c_double*4),
              ('longitudinal_acceleration_mps2',C.c_double),
              ('lateral_acceleration_mps2',C.c_double),
              ('yaw_acceleration_radps2',C.c_double)]
