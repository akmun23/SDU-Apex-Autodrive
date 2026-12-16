"""Generate geometrically distinct literal one-tick timing proposals."""
import hashlib
import numpy as np
from optimizer_periodic_replay import SCALES,STEER_MAX


def alternative_one_tick(q, ticks, raw, excluded, poll):
    """Shorten one different hold, ranking exact local defects and repairability.

    This is only a heuristic initializer. Its short-horizon score may not reject
    another producer or substitute for full-model shooting and physical replay.
    """
    dt=np.asarray(ticks,dtype=np.int64)
    ids=np.flatnonzero(dt>1)
    if not len(ids):return None
    scale=np.array(SCALES)
    directions=np.array([.18,.16])
    jac=raw.jacobian()
    ranked=[]
    for j in ids:
        if j%16==0:poll()
        n=dt.copy();n[j]-=1
        clock_id=hashlib.sha256(n.astype('<i8').tobytes()).hexdigest()
        if clock_id in excluded:
            continue
        row=q[j].copy()
        normal=np.r_[row,dt[j]*.001]
        shorter=np.r_[row,n[j]*.001]
        try:
            a=np.asarray(raw(normal)).reshape(21)
            b=np.asarray(raw(shorter)).reshape(21)
            jac_j=np.asarray(jac(shorter,b))[:,21:23]/scale[:,None]
        except RuntimeError:
            continue
        residual=(b-a)/scale
        normal_j=jac_j*directions[None,:]
        H=normal_j.T@normal_j+5.e-4*np.eye(2)
        du=-(np.linalg.solve(H,normal_j.T@residual))*directions
        upper=np.array([STEER_MAX,1.])-row[21:]
        lower=np.array([-STEER_MAX,.001])-row[21:]
        du=np.clip(du,lower,upper)
        score=float(np.max(np.abs(residual+jac_j@du))+.02*np.linalg.norm(du))
        ranked.append((score,int(j),n,du,clock_id))
    if not ranked:
        return None
    score,j,n,du,clock_id=min(ranked,key=lambda a:(a[0],a[1]))
    z=q.copy()
    z[j,21:]+=du
    z[j,21]=np.clip(z[j,21],-STEER_MAX,STEER_MAX)
    z[j,22]=np.clip(z[j,22],.001,1.)
    return z,tuple(map(int,n)),dict(hold=j,fingerprint=clock_id,proposal_score=score)
