"""Read source tire limits and propose positive-drive commands (not a proof)."""
from __future__ import annotations
import math
import re
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class TireSeed:
    ax: float
    ay: float
    drag: float
    mass: float
    radius: float
    damping: float
    inertia: float
    torque: float
    slip_peak: float
    slip_offset: float


def limits(repo):
    """Read pinned source parameters; reject unsupported changes to the tire layout."""
    root = Path(repo)/'f1tenth_mpc'
    text = (root/'src/unity_source_plant.cpp').read_text()
    header = (root/'include/unity_source_plant_c.h').read_text()

    def literal(token):
        token = token.strip()
        if token.startswith('UNITY_SOURCE_'):
            match = re.search(r'^#define\s+'+re.escape(token)+r'\s+([^\s]+)', header, re.M)
            if not match:
                raise ValueError('missing source symbol '+token)
            token = match[1]
        x = float(token)
        if not math.isfinite(x):
            raise ValueError('invalid tire constant')
        return x

    def scalar(name):
        match = re.search(r'constexpr double '+name+r'\s*=\s*([^;]+);', text)
        if not match:
            raise ValueError('missing source constant '+name)
        return literal(match[1])

    def curve(name):
        match = re.search(r'constexpr std::array<double, 5> '+name+r'\s*\{([^}]+)\};', text)
        if not match:
            raise ValueError('missing tire curve '+name)
        values = [literal(x) for x in match[1].split(',')]
        if len(values) != 5 or min(values) <= 0. or not 0. < values[0] < values[2] < 1.:
            raise ValueError('unsupported tire curve')
        return values

    fx, fy = curve('kForwardCurve'), curve('kSideCurve')
    mass, wheel_mass = scalar('kMassKg'), scalar('kWheelMassKg')
    radius = scalar('kWheelRadiusM')
    slip_def = re.search(r'constexpr double kLongitudinalSlipSpeedOffsetM\s*=\s*'
                         r'([\d.eE+-]+)\s*\*\s*kPhysXToleranceScaleLengthM\s*;', text)
    if not slip_def:
        raise ValueError('unsupported source longitudinal slip offset')
    slip_offset = literal(slip_def[1])*scalar('kPhysXToleranceScaleLengthM')
    total_rest = mass+4*wheel_mass
    # Static aggregate assuming grounded wheels and a linear-region load filter.
    g = scalar('kGravity')
    ratio = mass/total_rest
    lo = scalar('kTireLoadFilterMin')
    hi = scalar('kTireLoadFilterMax')
    ylo = scalar('kTireLoadFilterMinValue')
    yhi = scalar('kTireLoadFilterMaxValue')
    if not (0 < ratio and lo < ratio < hi and g > 0 and radius > 0):
        raise ValueError('invalid tire constants')
    load_per_mass = g*(ylo+(ratio-lo)*(yhi-ylo)/(hi-lo))/ratio
    return TireSeed(load_per_mass*fx[1]*fx[4], load_per_mass*fy[1]*fy[4],
                    scalar('kDragPerS'), mass, radius, scalar('kWheelDampingRate'),
                    .5*wheel_mass*radius**2, scalar('kMotorTorqueNm'), fx[0], slip_offset)


def positive_throttle(p, speed, omega, request_ax, kappa, rho, dt):
    """Approximate pre-peak torque, strict positive gas; use actual actuator state.

    omega is mean of four current wheel angular rates; request_ax is the desired
    longitudinal acceleration including feedback (but excluding drag).
    """
    if not (all(math.isfinite(x) for x in (speed,omega,request_ax,kappa,rho,dt))
            and speed > 0 and dt > 0 and 0 < rho <= 1):
        raise ValueError('invalid pilot control')
    lateral = kappa*speed*speed/p.ay
    room = math.sqrt(max(0., rho*rho-lateral*lateral))
    x = max(-room, min(room, (request_ax+p.drag*speed)/p.ax))
    low, high = 0., 1.
    for _ in range(16):
        t = .5*(low+high)
        if t+t*t*(1.-t) < abs(x):
            low = t
        else:
            high = t
    slip = math.copysign(p.slip_peak*low,x)
    surface = ((speed+p.slip_offset*slip)/(1.-slip) if slip >= 0.
               else speed+slip*(speed+p.slip_offset))
    target = surface/p.radius
    torque = 4*(p.damping*target+p.inertia*(target-omega)/dt)+p.mass*p.radius*p.ax*x
    return max(.001, min(1., torque/p.torque))
