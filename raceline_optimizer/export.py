"""Controller raceline CSV from a witness, replayed afresh before anything is written."""
import argparse
from pathlib import Path

import numpy as np

from raceline_optimizer.track.authority import prepare_authority
from raceline_optimizer.track.ros_map_io import resolve_ros_map
from raceline_optimizer.verify.native import NativeOrbit
from raceline_optimizer.verify.replay import load_fixture, publish_new

HEADER = 's_m,x_m,y_m,psi_rad,kappa_radpm,body_forward_speed_mps,acceleration_mps2,d_left_m,d_right_m'
TICK_S = .001


def reference(trace, grid):
    """One row per 1 ms tick of the replayed lap; geometry is the trace itself, never smoothed."""
    x = np.asarray(trace, dtype=float)
    point, speed = x[:-1, :2], x[:-1, 3]
    # Use the actual final replay step rather than a chord forced back to
    # row zero. A micrometre-scale closure residual can dominate the local
    # curvature derivative at this seam.
    forward = np.diff(x[:, :2], axis=0)
    backward = np.roll(forward, 1, axis=0)
    if not np.isfinite(x).all() or np.any(np.linalg.norm(forward, axis=1) <= 0.):
        raise ValueError('replayed lap has degenerate geometry')
    chord = backward + forward
    if np.any(np.linalg.norm(chord, axis=1) <= 0.):
        raise ValueError('replayed lap has degenerate centered geometry')
    heading = np.unwrap(np.arctan2(chord[:, 1], chord[:, 0]))
    curvature = 2. * (backward[:, 0] * forward[:, 1] - backward[:, 1] * forward[:, 0]) / (
        np.linalg.norm(backward, axis=1) * np.linalg.norm(forward, axis=1) * np.linalg.norm(chord, axis=1))
    acceleration = (np.roll(speed, -1) - np.roll(speed, 1)) / (2. * TICK_S)
    station = np.r_[0., np.cumsum(np.linalg.norm(forward, axis=1))[:-1]]
    return np.column_stack([station, point, heading, curvature, speed, acceleration,
                            grid.side_clearances(point, heading)])


def export(repo, image, metadata, direction, route_id, witness, cache, output):
    authority = prepare_authority(image, metadata, direction=direction, selected_route_id=route_id, racing=True)
    plant = NativeOrbit(repo, cache)
    record = load_fixture(witness, expected_map=authority.map_digest, expected_route=authority.route.sha256,
                          expected_model=plant.digest, expected_winding=authority.route.winding)
    proof = plant.prove(record, authority, poll=lambda: None)
    rows = reference(proof['trace'], authority.grid)
    def write(path):
        with path.open('xb') as stream:
            np.savetxt(stream, rows, delimiter=',', fmt='%.12g', header=HEADER)

    publish_new(output, write)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--map', type=Path, required=True, help='ROS map YAML path')
    parser.add_argument('--direction', choices=('clockwise','counterclockwise'), required=True)
    parser.add_argument('--route-id')
    parser.add_argument('--witness', type=Path, required=True)
    parser.add_argument('--native-cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='new CSV path; an existing file is never replaced')
    args = parser.parse_args()
    image, metadata = resolve_ros_map(args.map)
    args.native_cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    proof = export(args.repo_root.resolve(strict=True), image, metadata, args.direction, args.route_id,
                   args.witness.resolve(strict=True), args.native_cache, args.output)
    print(f"{proof['lap_s']:.3f} s, {proof['extra_mm']:+.3f} mm above the 50 mm requirement")


if __name__ == '__main__':
    raise SystemExit(main())
