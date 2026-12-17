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


def alternative_transfer(q, ticks, sector, raw, excluded, poll):
    """Make room in one sector while taking two ticks from another.

    Unlike a single deletion, both controls may change over paired holds. The
    local score orders attempts; it says nothing about feasibility of a lap.
    """
    dt=np.asarray(ticks,dtype=np.int64)
    sector=np.asarray(sector,dtype=int)
    if sector.shape!=dt.shape:
        raise ValueError('timing sectors must match hold count')
    scale=np.array(SCALES)
    directions=np.array([.18,.16])
    jac=raw.jacobian()
    edits={-2:[],1:[]}
    for j,n0 in enumerate(dt):
        if j%16==0:poll()
        row=q[j].copy()
        try:a=np.asarray(raw(np.r_[row,n0*.001])).reshape(21)
        except RuntimeError:continue
        for change in (-2,1):
            n=int(n0+change)
            if not 1<=n<=250:continue
            u=np.r_[row,n*.001]
            try:
                b=np.asarray(raw(u)).reshape(21)
                J=np.asarray(jac(u,b))[:,21:23]/scale[:,None]
            except RuntimeError:
                continue
            r=(b-a)/scale
            H=J*directions[None,:]
            du=-np.linalg.solve(H.T@H+5.e-4*np.eye(2),H.T@r)*directions
            du=np.clip(du,np.array([-STEER_MAX,.001])-row[21:],np.array([STEER_MAX,1.])-row[21:])
            score=float(np.max(np.abs(r+J@du))+.02*np.linalg.norm(du))
            if np.isfinite(score):
                edits[change].append((score,j,du))
    # Preserve a shortlist from every signed sector even when some sectors have
    # many more holds or unusually small proxy defects.
    def shortlist(items):
        return [v for i in np.unique(sector)
                for v in sorted((p for p in items if sector[p[1]]==i),
                                key=lambda p:(p[0],p[1]))[:8]]
    subtract,add=map(shortlist,(edits[-2],edits[1]))
    pairs=[]
    for a0,i,du in subtract:
        poll()
        for b0,j,dv in add:
            if sector[i]==sector[j]:continue
            n=dt.copy();n[i]-=2;n[j]+=1
            key=hashlib.sha256(n.astype('<i8').tobytes()).hexdigest()
            if key not in excluded:
                pairs.append((a0+b0,i,j,du,dv,key,n))
    if not pairs:return None
    score,i,j,du,dv,key,n=min(pairs,key=lambda p:(p[0],p[1],p[2]))
    z=q.copy();z[i,21:]+=du;z[j,21:]+=dv
    z[:,21]=np.clip(z[:,21],-STEER_MAX,STEER_MAX)
    z[:,22]=np.clip(z[:,22],.001,1.)
    return z,tuple(map(int,n)),dict(holds=[i,j],changes_ms=[-2,1],fingerprint=key,proposal_score=score)


def wider_transfer(q, ticks, sector, raw, excluded, poll, *, give, used_pairs=()):
    """Offer a larger redistribution while shortening the whole lap by one tick.

    Re-evaluate the exact native local transition *after* clipping controls.
    Alternate signed sector pairs before retrying different holds in one pair.
    """
    dt=np.asarray(ticks,dtype=np.int64)
    sector=np.asarray(sector,dtype=int)
    if sector.shape!=dt.shape or give not in (2,3):
        raise ValueError('invalid wide timing transfer')
    take=-give-1
    scale=np.array(SCALES)
    directions=np.array([.18,.16])
    jac=raw.jacobian()
    edits={take:[],give:[]}
    for i,k in enumerate(dt):
        if i%16==0:poll()
        row=q[i]
        try:base=np.asarray(raw(np.r_[row,k*.001])).reshape(21)
        except RuntimeError:continue
        for change in edits:
            n=int(k+change)
            if not 1<=n<=250:continue
            u=np.r_[row,n*.001]
            try:
                end=np.asarray(raw(u)).reshape(21)
                A=np.asarray(jac(u,end))[:,21:23]/scale[:,None]*directions
                f=(end-base)/scale
                du=-np.linalg.solve(A.T@A+5.e-4*np.eye(2),A.T@f)*directions
                command=np.clip(row[21:]+du,[-STEER_MAX,.001],[STEER_MAX,1.])
                actual=np.asarray(raw(np.r_[row[:21],command,n*.001])).reshape(21)
            except (RuntimeError,np.linalg.LinAlgError):
                continue
            score=float(np.max(np.abs((actual-base)/scale))+.015*np.linalg.norm(command-row[21:]))
            if np.isfinite(score):edits[change].append((score,i,command))

    def shortlist(items):
        return [v for k in np.unique(sector)
                for v in sorted((p for p in items if sector[p[1]]==k),
                                key=lambda p:(p[0],p[1]))[:10]]

    counts={}
    ranked=[]
    subtract,add=map(shortlist,(edits[take],edits[give]))
    for a,i,ui in subtract:
        poll()
        for b,j,uj in add:
            if sector[i]==sector[j]:continue
            pair=int(sector[i]),int(sector[j])
            n=dt.copy();n[i]+=take;n[j]+=give
            key=hashlib.sha256(n.astype('<i8').tobytes()).hexdigest()
            if key in excluded:
                counts[pair]=counts.get(pair,0)+1
            else:
                ranked.append((a+b,i,j,ui,uj,n,key,pair))
    if not ranked:return None
    score,i,j,ui,uj,n,key,pair=min(ranked,key=lambda p:(p[-1] in used_pairs,counts.get(p[-1],0),p[0],p[1],p[2]))
    z=q.copy();z[i,21:]=ui;z[j,21:]=uj
    return z,tuple(map(int,n)),dict(holds=[i,j],changes_ms=[take,give],fingerprint=key,
                                  signed_sectors=list(pair),proposal_score=score)
