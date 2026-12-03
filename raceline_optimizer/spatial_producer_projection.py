"""Experimental full-circle dynamic projection using a block-cyclic Jacobian.
All results, even successful projections, require unchanged independent 1 ms checks.
"""
import json,time
import numpy as np
import casadi as ca
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from command_ocp import production_command_map,save_command_checkpoint,STATE_SCALES
from scipy.ndimage import minimum_filter1d
from map_track import MapGrid, _FOOTPRINT_UNSAMPLED_CORRECTION
from rigid_pose_polish import footprint_points


def project(seed,out,*,repo,map_path,margin,trace=None,reserve=.0015,poll):
    iters=15
    with np.load(seed,allow_pickle=False) as dat:
        X=dat['state'].copy(); U=dat['controls'].copy(); digest=str(dat['source_sha256'].item())
    f,dig=production_command_map(repo,repo/'build_task/command_ocp')
    if dig!=digest:raise ValueError('seed and source build digest differ')
    N=U.shape[1];nx=21;nz=23
    sym=ca.MX.sym('z',nz)
    A=ca.Function('D',[sym],[ca.jacobian(f(sym),sym)]).map(N,'serial'); P=f.map(N,'serial')
    winding=round((X[2,-1]-X[2,0])/(2*np.pi));Z=np.vstack([X[:,:-1],U]).T.copy()
    # Weights for least normalized departure from seed: hold geometry more tightly than suspension.
    dz=np.r_[np.array([.025,.025,.035,.15,.13,.20]),.4*STATE_SCALES[6:],.045,.075]
    sc=STATE_SCALES; Zref=Z.copy()
    low=np.full(nz,-np.inf);hi=np.full(nz,np.inf);low[[21,22]]=[-np.pi/6,.001];hi[[21,22]]=[np.pi/6,1.]
    def res(z):
        target=np.roll(z[:,:nx],-1,axis=0);target[-1,2]+=winding*2*np.pi
        pred=np.asarray(P(z.T)).T
        return (pred-target)/sc
    # Off-diagonal block fixed, row i contains local derivative and next-state negative identity.
    ids=np.arange(N)[:,None]*nx+np.arange(nx); cols=((np.arange(N)+1)%N)[:,None]*nz+np.arange(nx)
    nextJ=sp.coo_matrix((np.tile(-dz[:nx]/sc,N),(ids.ravel(),cols.ravel())),shape=(N*nx,N*nz)).tocsr()
    cuts=None if trace is None else TickCuts(repo,map_path,dig,trace,margin,reserve,nz,dz)
    def combined(z):return res(z).ravel() if cuts is None else np.r_[res(z).ravel(),cuts.measure(z)[0]]
    data=[];tic=time.monotonic()
    # combined() uses the fixed source, scale and (if present) fixed tick-cut
    # list of this projection. An accepted trial is the next iterate verbatim.
    accepted_residual=None
    for iteration in range(iters+1):
        poll()
        err=combined(Z) if accepted_residual is None else accepted_residual
        accepted_residual=None
        nrm=np.linalg.norm(err); mx=float(np.max(abs(err))); data.append(dict(iter=iteration,scaled_max=mx,rms=float(nrm/np.sqrt(err.size))))
        if mx<4e-7 or iteration==iters:break
        blocks=np.asarray(A(Z.T)).reshape(nx,N,nz).transpose(1,0,2)*dz[None,None,:]/sc[None,:,None]
        J=sp.block_diag(list(blocks),format='csr')+nextJ
        if cuts is not None:J=sp.vstack([J,cuts.measure(Z,True)[1]],format="csr")
        # Active-set normalized least-change under linearized continuity equations.
        fixed=np.zeros(Z.shape,bool);brk=np.zeros_like(Z); rawboundlo=(low-Z)/dz; rawboundhi=(hi-Z)/dz
        for b in range(7):
            free=(~fixed).ravel().astype(float);Jf=J.multiply(free[None,:]).tocsr()
            rhs=-err.ravel()-J@brk.ravel()
            gram=(Jf@Jf.T+2.e-8*sp.eye(J.shape[0])).tocsc()
            step=(Jf.T@spsolve(gram,rhs)).reshape(N,nz)+brk
            hits=(step<rawboundlo-1e-10)|(step>rawboundhi+1e-10)
            hits&=~fixed
            if not np.any(hits):break
            fixed|=hits;brk[hits]=np.clip(step,rawboundlo,rawboundhi)[hits]
        step=np.clip(step,rawboundlo,rawboundhi)*dz
        # Solve the *actual* source residual at each line-search proposal.
        accepted=False
        for alpha in (1.,.5,.25,.125,.0625,.03125,.015625):
            poll()
            zp=Z+alpha*step
            try:trial=combined(zp)
            except RuntimeError:continue
            if not np.all(np.isfinite(trial)):continue
            if np.linalg.norm(trial)<nrm*(1-1.e-7):
                Z=zp
                accepted_residual=trial.copy()
                accepted=True
                break
        if not accepted:break
    zfin=np.column_stack([Z[:,:nx].T,Z[0,:nx]]);zfin[2,-1]+=winding*2*np.pi
    mx=float(np.max(np.abs(res(Z)))); us=Z[:,nx:].T
    out.mkdir(parents=True,exist_ok=True)
    save_command_checkpoint(out/'witness.npz',zfin,us,digest,mx,len(data)-1)
    diag=dict(cut_sample_ids=cuts.inds.tolist() if cuts else [],reserve_m=reserve if cuts else None,history=data,elapsed_s=time.monotonic()-tic,max_move_from_initial_path_m=float(np.max(np.linalg.norm((Z-Zref)[:,:2],axis=1))),certified=False)
    (out/'projection.json').write_text(json.dumps(diag,indent=2))
    return mx


class TickCuts:
    def __init__(self,repo,map_path,digest,trace,margin,reserve,nz,dz):
        self.grid=MapGrid.load(map_path);self.margin=margin;self.target=reserve;self.nz=nz;self.dz=dz
        with np.load(trace,allow_pickle=False) as d: xy=d['state']
        pts=footprint_points(xy[:,:-1])
        slack=self.grid.distance(pts).min(axis=1)-_FOOTPRINT_UNSAMPLED_CORRECTION-margin
        ids = np.flatnonzero(
            (slack == minimum_filter1d(slack, size=11, mode='wrap')) &
            (slack < reserve + .003)
        )
        # Broad plateaus need not create thousands of identical active rows.
        # Keep the worst stations if a pathological map makes every sample active.
        if len(ids) > 96:
            ids = np.sort(ids[np.argsort(slack[ids], kind='stable')[:96]])
        self.inds = ids
        # Map trace row m onto the previous source boundary with 1..25 real ticks;
        # use last seam for m=0. Translate/yaw gauge is built into production source.
        self.interval=((self.inds-1)//25)%((xy.shape[1]-1)//25)
        self.tick=((self.inds-1)%25)+1
        self.func={};self.der={};z=ca.MX.sym('z',nz)
        prefix=ca.external('sdu_command_prefix',str(repo/'build_task/command_ocp'/f'command_ocp_{digest[:20]}.so'))
        for tick in set(self.tick):
            sub=z[:3] if tick==0 else prefix(ca.vertcat(z,.001*int(tick)))[:3]
            self.func[tick]=ca.Function('cutval',[z],[sub]);self.der[tick]=ca.Function('cutjac',[z],[ca.jacobian(sub,z)])
    def measure(self,Z,with_jac=False):
        pts=np.asarray([np.asarray(self.func[t](Z[i])).ravel() for i,t in zip(self.interval,self.tick)]).T
        if not len(self.inds):return np.array([]),sp.csr_matrix((0,Z.size))
        def value(x): return self.grid.distance(footprint_points(x)).min(axis=1)-_FOOTPRINT_UNSAMPLED_CORRECTION-self.margin
        val=value(pts);act=val<self.target;unit=.025
        res=np.minimum(val-self.target,0)/unit
        if not with_jac:return res,None
        # Derivative of the actual footprint clear/signed distance around each active point.
        grads=np.array([(value(pts+v[:,None])-value(pts-v[:,None]))/2e-6 for v in np.eye(3)*1e-6]).T
        blocks=np.array([(grad@np.asarray(self.der[t](Z[i])))*self.dz/unit if active else np.zeros(self.nz)
                         for active,grad,i,t in zip(act,grads,self.interval,self.tick)])
        cols=(self.nz*self.interval[:,None]+np.arange(self.nz)).ravel();rows=np.repeat(np.arange(len(res)),self.nz)
        return res,sp.coo_matrix((blocks.ravel(),(rows,cols)),shape=(len(res),Z.size)).tocsr()
