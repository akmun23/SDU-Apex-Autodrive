"""Generate a candidate periodic command tape from map geometry, not an old witness.

The pilot closes its own loop under source dynamics. A phase-locked second
controller removes the mismatch between the lap crossing and a command boundary.
The output is ONLY an initializer: certify_witness and the selected-route proof
must run unchanged before it can become a campaign parent or an export.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from command_ocp import STATE_SCALES
from plant_library import STEER_MAX, SourcePlant

_DS = .01
_DT = .025
_MIN_GAS = .001


def _poll(cancel):
    if cancel():
        raise KeyboardInterrupt('driven initializer cancelled')


def _line(reference):
    data = np.loadtxt(reference, delimiter=',', comments='#')
    if (data.ndim != 2 or data.shape[1] < 9 or len(data) < 12
            or not np.isfinite(data).all() or np.any(data[:, 5] <= 0.)):
        raise ValueError('invalid map initializer')
    xy = np.vstack((data[:, 1:3], data[0, 1:3]))
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    if np.min(step) <= 1.e-8:
        raise ValueError('degenerate map initializer')
    s = np.r_[0., np.cumsum(step)]
    curve = CubicSpline(s, xy, bc_type='periodic')
    at = np.arange(0., s[-1], _DS)
    tangent, second = curve(at, 1), curve(at, 2)
    norm = np.linalg.norm(tangent, axis=1)
    if len(at) < 12 or not np.isfinite(norm).all() or np.min(norm) < 1.e-6:
        raise ValueError('invalid map tangent')
    heading = np.arctan2(tangent[:, 1], tangent[:, 0])
    winding = round(np.diff(np.unwrap(np.r_[heading, heading[0]])).sum()/math.tau)
    if abs(winding) != 1:
        raise ValueError('map must describe one closed circuit')
    curvature = (tangent[:, 0]*second[:, 1]-tangent[:, 1]*second[:, 0])/norm**3
    return curve(at), heading, curvature, winding


def _straight(plant, gas, initial, cancel):
    """Measure a distance/speed table for guesses, not a feasibility bound."""
    current = plant.reset(0., 0., 0., initial)
    speed, rate = [], []
    for i in range(30000):
        if i % 128 == 0:
            _poll(cancel)
        before = current.u
        current = plant.step(0., gas, duration_s=.001)
        acceleration = (current.u-before)*1000.
        speed.append(current.u if gas == 1. else before)
        rate.append(max(1.e-4, acceleration if gas == 1. else -acceleration))
        if (gas == 1. and (acceleration < .001 or current.u >= 16.)) or current.u <= .35:
            break
    else:
        raise ValueError('source pilot could not measure a straight-line profile')
    if gas != 1.:
        speed = np.minimum.accumulate(speed)[::-1]
        rate.reverse()
    else:
        speed = np.maximum.accumulate(speed)
    values, idx = np.unique(speed, return_index=True)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('invalid pilot speed profile')
    a = np.asarray(rate)[idx]
    distance = np.r_[0., np.cumsum(np.diff(values**2)/(a[1:]+a[:-1]))]
    return values, distance


def _envelope(speed, table):
    """Sweep both copies of a periodic curve in distance-to-speed coordinates."""
    values, distance = table
    station = np.arange(2*len(speed))*_DS
    cap = np.interp(speed, values, distance)
    reached = np.minimum.accumulate(np.tile(cap, 2)-station)+station
    return np.minimum(speed, np.interp(reached[len(speed):], distance, values))


def _command(steer, gas):
    return min(max(steer, -STEER_MAX), STEER_MAX), min(max(gas, _MIN_GAS), 1.)


def _state(current, plant):
    return np.array((current.x, current.y, current.yaw, *plant.input.state[:18]))


def _drive(line, target, plant, parameters, grid, margin, cancel):
    point, heading, curvature, _ = line
    x, y = point.T
    count, index, total = len(point), 0, 0
    wheelbase = parameters['kWheelbaseM']
    drag = 4*parameters['kWheelDampingRate']/(parameters['kWheelRadiusM']*parameters['kMotorTorqueNm'])
    current = plant.reset(x[0], y[0], heading[0], target[0])
    radius = min(120, count//3)
    window = np.arange(-radius, radius+1)
    states, commands, crossings, indices = [], [], [], []
    # Bound bad or looping initializers. This is not a limit on solver iterations.
    for i in range(math.ceil(2.4*count*_DS/(_DT*.35))):
        if i % 64 == 0:
            _poll(cancel)
        a, b, yaw, v = current.x, current.y, current.yaw, current.u
        ix = (index+window) % count
        j = np.argmin((x[ix]-a)**2+(y[ix]-b)**2)
        total += window[j]
        index = ix[j]
        if (not .35 <= v <= 16. or total < 0 or abs(window[j]) == radius or
                not grid.footprint_clearance(a, b, yaw, margin=margin) >= 0.):
            return None
        states.append(_state(current, plant))
        indices.append(index)
        if total >= (len(crossings)+1)*count:
            crossings.append(i)
            if len(crossings) == 2:
                first, last = crossings
                return (np.array(states[first:last+1]).T, np.array(commands[first:last]).T,
                        np.asarray(indices[first:last+1]))
        left = -(a-x[index])*math.sin(heading[index])+(b-y[index])*math.cos(heading[index])
        error = math.remainder(heading[index]-yaw, math.tau)
        preview = (index+round(v*_DT/_DS)) % count
        steer = math.atan(wheelbase*curvature[preview])+error-math.atan(2.*left/(v+1.))
        commands.append(_command(steer, drag*(2*target[index]-v)))
        current = plant.step(*commands[-1], duration_s=_DT)
    return None


def _settle(plant, pilot, winding, grid, margin, cancel):
    """Follow a time-locked tape continuously until its full state repeats."""
    ref, feed, _ = pilot
    plant.reset(*ref[:3, 0], ref[3, 0])
    plant.input.state[:18] = ref[3:, 0]
    plant.input.suspension_history_initialized = 1
    state = ref[:, 0].copy()
    for _ in range(7):
        states, commands = [state], []
        for i in range(feed.shape[1]):
            if i % 64 == 0:
                _poll(cancel)
            dx, dy, yaw_error, dv = ref[:4, i]-state[:4]
            if abs(dx)+abs(dy) > .6 or not .35 <= state[3] <= 16.:
                return None
            c, s = math.cos(ref[2, i]), math.sin(ref[2, i])
            steer = (feed[0, i]+math.remainder(yaw_error, math.tau)
                     +math.atan(2.*(-s*dx+c*dy)/(state[3]+1.)))
            gas = feed[1, i]+.055*(dv+1.5*(c*dx+s*dy))
            commands.append(_command(steer, gas))
            state = _state(plant.step(*commands[-1], duration_s=_DT), plant)
            states.append(state)
        error = state-states[0]
        error[2] -= winding*math.tau
        residual = float(np.max(np.abs(error)/STATE_SCALES))
        if residual <= 1.e-6:
            x = np.asarray(states).T
            u = np.asarray(commands).T
            if (not np.isfinite(x).all() or not np.isfinite(u).all()
                    or np.max(np.abs(x[[12, 14]])) > math.pi/3
                    or np.max(np.abs(x[10])) > .1 or np.max(np.abs(x[16])) > STEER_MAX
                    or not .35 <= state[3] <= 16.
                    or not all(grid.footprint_clearance(*pose, margin=margin) >= 0.
                               for pose in x[:3].T)):
                return None
            return x, u, residual
    return None


def _local_gain(point, pilot):
    """Protect difficult corners and their approach, redistribute speed elsewhere."""
    x, _, ids = pilot
    error = np.zeros(len(point))
    np.maximum.at(error, ids, np.linalg.norm(x[:2].T-point[ids], axis=1))
    # Spatial, cyclic support; the pilot can travel up to 40 cm per command.
    error = maximum_filter1d(error, 40, mode='wrap')
    error = maximum_filter1d(np.roll(error, -130), 312, mode='wrap')
    error = gaussian_filter1d(error, 30, mode='wrap')
    return np.clip(1.-2.*error/max(1.e-6, error.max()), 0., 1.)


def driven_seed(reference, repo, grid, *, margin, cancel, parameters):
    """Best prepared (states, commands, scaled residual), or None for normal fallback."""
    _poll(cancel)
    line = _line(reference)
    plant = SourcePlant(repo, repo/'build_task/source_witness')
    gain = _straight(plant, 1., .35, cancel)
    top = min(16., gain[0][-1])
    shed = _straight(plant, _MIN_GAS, top, cancel)
    curvature = np.maximum(np.abs(line[2]), 1.e-9)
    best = None
    fastest = None

    def attempt(scale):
        nonlocal best, fastest
        _poll(cancel)
        speed = np.minimum(top, np.sqrt(scale/curvature))
        speed = _envelope(_envelope(speed, gain)[::-1], shed)[::-1]
        pilot = _drive(line, speed, plant, parameters, grid, margin, cancel)
        if pilot is None:
            return False
        if best is not None and pilot[1].shape[1] >= best[1].shape[1]:
            return True
        result = _settle(plant, pilot, line[3], grid, margin, cancel)
        if result is None:
            return False
        best, fastest = result, (pilot, scale)
        return True

    # Start with a spread of pace targets, then refine only near a success.
    # This is a seed search; no inference of global feasibility or monotonicity.
    high = 12.
    for low in (8., 6., 4.5, 3.375, 2.5, 1.5):
        if attempt(low):
            break
        high = low
    if best is None:
        return None
    for _ in range(3):
        scale = (high+low)/2
        if attempt(scale):
            low = scale
        else:
            high = scale
    pilot, base = fastest
    local = _local_gain(line[0], pilot)
    if np.max(local) > .01:
        for extra in (.35, .75, .15):
            attempt(base*(1.+extra*local))
    return best

