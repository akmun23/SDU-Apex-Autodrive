"""Fixed-clock rigid-body clearance proposals. Independent native proof is mandatory."""
import itertools
import math
import numpy as np
from scipy.optimize import linprog
from optimizer_route_contract import ordered_crossings
from optimizer_variable_witness import make_fixture
from optimizer_periodic_replay import SCALES


def _transform(x,v,pivot):
    cos,sin=math.cos(v[2]),math.sin(v[2])
    z=x.copy()
    z[:,:2]=pivot+(x[:,:2]-pivot)@np.array([[cos,sin],[-sin,cos]])+v[:2]
    z[:,2]+=v[2]
    return z


def _refine_pose(trace, wall, gates, pivot, center, clear, poll, time_left):
    """Refine the coarse shortlist on the worst full-replay wall poses."""
    def distances(v, poses):
        shifted=_transform(poses,v,pivot)
        return wall(shifted[:,:2],shifted[:,2])

    # A local pose step can balance opposite walls between grid samples.
    # Only use the LP to propose; every accepted pose is scored intact.
    for _ in range(8):
        poll()
        if time_left()<=.05:
            break
        worst=float(np.min(clear))
        active=clear<=worst+.001
        poses=trace[active]
        step=np.eye(3)*1.e-6
        grad=np.array([(distances(center+h,poses)-distances(center-h,poses))/2.e-6
                       for h in step]).T
        if not np.isfinite(grad).all():
            break
        found=False
        for radius in (.0004,.0001,.000025):
            poll()
            remaining=time_left()
            if remaining<=.05:
                break
            fit=linprog((0.,0.,0.,-1.),A_ub=np.c_[-grad,np.ones(len(poses))],
                b_ub=clear[active]-worst,bounds=((-radius,radius),(-radius,radius),
                (-radius/4,radius/4),(None,None)),method='highs',
                options={'time_limit':remaining})
            poll()
            if time_left()<=.05:
                break
            if not fit.success or not np.isfinite(fit.x).all() or fit.x[-1]<=1.e-8:
                continue
            v=center+fit.x[:3]
            if np.linalg.norm(v[:2])>.036 or abs(v[2])>.008:
                continue
            shifted=_transform(trace,v,pivot)
            trial=wall(shifted[:,:2],shifted[:,2])
            if float(np.min(trial))<=worst+1.e-8:
                continue
            try:
                ordered_crossings(shifted[:,:2],gates)
            except ValueError:
                continue
            center,clear=v,trial
            found=True
            break
        if not found:
            break
    return center,float(np.min(clear))


def rigid_margin_candidate(reference, proof, wall, gates, poll, *, time_left):
    """Propose one improved same-time witness, or return None.

    Rigid pose changes leave the command tape and knot clock untouched. The
    shortlist is heuristic; final acceptance must replay all 1 ms native
    states independently under the original route and clearance requirements.
    """
    trace=np.asarray(proof['trace'],dtype=float)
    if trace.shape!=(1+sum(reference.ticks),21) or not np.isfinite(trace).all():
        raise ValueError('invalid native reference trajectory')
    chart=np.asarray(reference.knots,dtype=float)
    baseline=wall(trace[:,:2],trace[:,2])
    center=np.zeros(3);best=float(np.min(baseline));prior=best;clear=baseline
    pivot=trace[:,:2].mean(axis=0)
    # Include the weakest sampled regions and the full baseline's global phase.
    sample=np.unique(np.r_[np.argsort(baseline)[:180],np.arange(0,len(trace),16)])
    thin=trace[sample]
    visited=set()
    for metres,radians in ((.012,.003),(.006,.0015),(.003,.00075),(.0015,.000375),(.00075,.0001875)):
        poll()
        if time_left()<=.05:
            break
        candidates=[]
        for a,b,c in itertools.product((-1,0,1),repeat=3):
            poll()
            if time_left()<=.05:
                break
            off=center+np.array((a*metres,b*metres,c*radians))
            key=tuple(np.round(off,12))
            if key in visited or np.linalg.norm(off[:2])>.036 or abs(off[2])>.008:
                continue
            visited.add(key)
            small=_transform(thin,off,pivot)
            candidates.append((float(np.min(wall(small[:,:2],small[:,2]))),key,off))
        for _,_,off in sorted(candidates,key=lambda x:(-x[0],x[1]))[:8]:
            poll()
            if time_left()<=.05:
                break
            shifted=_transform(trace,off,pivot)
            try:
                ordered_crossings(shifted[:,:2],gates)
            except ValueError:
                continue
            trial=wall(shifted[:,:2],shifted[:,2])
            exact=float(np.min(trial))
            if exact>best+1.e-10:
                center,best,clear=off,exact,trial
    center,best=_refine_pose(trace,wall,gates,pivot,center,clear,poll,time_left)
    if best-prior<.0001:
        return None
    moved=_transform(chart,center,pivot)
    return make_fixture(reference.ticks,reference.commands,moved,winding=reference.winding,
                        map_sha256=reference.map_sha256,route_sha256=reference.route_sha256,
                        model_sha256=reference.model_sha256,scales=SCALES)
