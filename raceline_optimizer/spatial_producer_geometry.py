"""Bounded spatial geometry and speed proposals. The proxy never qualifies a lap."""
import re
import time
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from map_track import MapGrid, _FOOTPRINT_LOCAL, _FOOTPRINT_UNSAMPLED_CORRECTION


def unit(v):
    return v/np.linalg.norm(v,axis=1)[:,None]

def vel(ds,k):
    # Min-plus envelope on a cycle. Shortest limiting-cap path need not change
    # direction: every backtrack adds strictly positive cost.
    caps=np.minimum(144.,12./np.maximum(1.e-10,np.abs(k)))
    forward=direction(ds,caps,8)
    back=direction(np.roll(ds,1)[::-1],caps[::-1],14)[::-1]
    v=np.sqrt(np.minimum(forward,back))
    return v,np.sum(2*ds/(v+np.roll(v,-1)))
def direction(ds,caps,g):
    s=np.r_[0.,np.cumsum(np.tile(ds,2))[:-1]]
    return (np.minimum.accumulate(np.tile(caps,2)-g*s)+g*s)[len(ds):]

class Source:
    def __init__(self,trace,map_path,margin,desired_reserve):
        self.margin=margin; self.desired_reserve=desired_reserve
        with np.load(trace,allow_pickle=False) as d:tr=d['state']
        xy=tr[:2].T.copy(); xy-=np.linspace(0,1,len(xy))[:,None]*(xy[-1]-xy[0]);xy[-1]=xy[0]
        self.s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        self.length=self.s[-1]
        self.yaw=np.unwrap(tr[2])
        fine=CubicSpline(self.s,xy,bc_type='periodic')
        # Fixed 4.15 cm spatial representation across all search/scoring meshes.
        b=np.linspace(0,self.length,641);bp=fine(b);bp[-1]=bp[0]
        self.bs=CubicSpline(b,bp,bc_type='periodic')
        t=unit(self.bs(b,1)); n=np.column_stack([-t[:,1],t[:,0]]);n[-1]=n[0]
        self.ns=CubicSpline(b,n,bc_type='periodic')
        self.grid=MapGrid.load(map_path)
    def knots(self,adaptive,m):
        q=np.linspace(0,self.length,1025);d=self.bs(q,1);dd=self.bs(q,2)
        k=(d[:,0]*dd[:,1]-d[:,1]*dd[:,0])/np.linalg.norm(d,axis=1)**3
        k=gaussian_filter1d(k[:-1],10,mode='wrap')
        k=np.r_[k,k[0]]
        density=1+1.6*np.sqrt(np.abs(k))+0.55*np.minimum(4,np.abs(np.gradient(k,q)))
        c=np.r_[0,np.cumsum(.5*(density[:-1]+density[1:])*np.diff(q))]
        return np.interp(np.linspace(0,c[-1],m+1),c,q) if adaptive else np.linspace(0,self.length,m+1)

class Spatial:
    def __init__(self,src,knots,n,offset=0):
        self.src=src;self.knots=knots; m=len(knots)-1;q=(np.arange(n)+offset)*src.length/n
        self.q=q
        self.b,self.db,self.ddb=[src.bs(q,order) for order in range(3)]
        self.nz,self.dnz,self.ddnz=[src.ns(q,order) for order in range(3)]
        eye=np.eye(m); spl=CubicSpline(knots,np.vstack([eye,eye[0]]),bc_type='periodic')
        self.B,self.DB,self.DDB=[spl(q,order) for order in range(3)]
        self.yaw0=np.interp(q,src.s,src.yaw)
        self.t0=np.arctan2(self.db[:,1],self.db[:,0]);self.calls=0;self.proven_losers=0
    def eval(self,co,full=False):
        return self._eval(co,full,np.inf)

    def _eval(self,co,full,cutoff):
        """A finite, validated scout may request only a comparison, not a score."""
        self.calls+=1
        h=(self.B@co)[:,None];dh=(self.DB@co)[:,None];ddh=(self.DDB@co)[:,None]
        xy=self.b+self.nz*h;d=self.db+self.dnz*h+self.nz*dh
        dd=self.ddb+self.ddnz*h+2*self.dnz*dh+self.nz*ddh
        vnorm=np.linalg.norm(d,axis=1)
        k=(d[:,0]*dd[:,1]-d[:,1]*dd[:,0])/vnorm**3
        ds=np.linalg.norm(np.roll(xy,-1,axis=0)-xy,axis=1)
        v,ts=vel(ds,k)
        # Both footprint penalties and the optional basin cost are nonnegative.
        # A strictly dominated proxy time cannot win this comparison. Never
        # prune a tie, a dense diagnostic, or an exact source replay.
        if not full and np.isfinite(cutoff) and np.isfinite(ts) and ts > cutoff:
            self.proven_losers+=1
            return np.inf
        tangent=np.arctan2(d[:,1],d[:,0])
        yaw=self.yaw0+np.angle(np.exp(1j*(tangent-self.t0)))
        # Exact repository pointwise metric for this surrogate yaw, not a rollout.
        grid=self.src.grid;pts=_FOOTPRINT_LOCAL
        c,s=np.cos(yaw)[:,None],np.sin(yaw)[:,None]
        p=np.stack([xy[:,0,None]+c*pts[:,0]-s*pts[:,1],
                   xy[:,1,None]+s*pts[:,0]+c*pts[:,1]],axis=-1)
        slack=grid.distance(p).min(axis=1)-_FOOTPRINT_UNSAMPLED_CORRECTION-self.src.margin
        w=np.maximum(self.src.desired_reserve-slack,0)
        cost=ts+12.*w.max()+1.3*np.linalg.norm(w)/np.sqrt(len(w))
        if full:
            return dict(proxy_s=ts,min_slack_m=slack.min(),ds=ds,v=v,k=k,xy=xy,q=self.q,yaw=yaw,cost=cost,min_tangent=vnorm.min(),offset_max_m=np.abs(h).max())
        return cost

def fmt(a):
    return {k:float(v) for k,v in a.items() if np.ndim(v)==0}

def scout(trace, map_path, margin, reserve, seed, basin, poll, *, focus=(), extra_cost=None):
    src=Source(trace,map_path,margin,reserve);m=18;rng=np.random.default_rng(seed);kn=src.knots(True,m)
    model=Spatial(src,kn,768)
    # This scout owns its freshly loaded grid. Inspect it once per search, not
    # per directional evaluation; arbitrary evaluators may produce hidden NaNs,
    # for which the original ordered minimum is not equivalent to pruning.
    grid=src.grid
    can_bound=(type(grid) is MapGrid and np.isfinite(grid.clearance).all()
               and np.isfinite(grid.origin).all() and np.isfinite(src.yaw).all()
               and np.isfinite([grid.yaw,grid.resolution,margin,reserve]).all()
               and grid.resolution>0)
    checks=[Spatial(src,kn,n,off) for n,off in [(1024,0),(2048,0.5),(4096,0.25)]]
    zero=np.zeros(m); phase=2*np.pi*kn[:-1]/src.length
    first=zero if basin==0 else .024*np.sin(2*phase+basin*1.6)+.02*np.sin(3*phase-basin)
    if focus:
        # Compact signed normal offsets use actual wall spans from the parent.
        # Support wraps at the physical seam; inactive straight sections stay available.
        first = .35*first
        for station, support, amplitude in focus:
            delta = np.abs((kn[:-1]/src.length-station+.5)%1.-.5) / support
            first += amplitude*np.maximum(1.-delta**2, 0.)**3
    a=first.copy()
    # Hard fix the reference position at s=0; heading is free for this first-stage design.
    a[0]=0
    base=model.eval(zero,True)
    base_dense=[fmt(t.eval(zero,True)) for t in checks]
    target = a.copy()
    def penalty(coeff):
        # Mild basin retention (focus only) and an optional caller cost, which
        # must be nonnegative to keep the proxy cutoff lossless. Neither is a
        # physical constraint.
        return ((.25*np.linalg.norm(coeff-target)**2 if focus else 0.)
                + (0. if extra_cost is None else extra_cost(coeff)))
    def objective(coeff,cutoff=np.inf):
        return model._eval(coeff,False,cutoff if can_bound else np.inf) + penalty(coeff)
    # Saved wall-clock progress can differ if a budget expires earlier/later;
    # every completed sweep with a fixed seed has the same selection.
    cost=objective(a);start=time.monotonic(); survivors=[]
    def checkpoint(stage):
        b=model.eval(a,True); dense=[fmt(t.eval(a,True)) for t in checks]
        diag=dict(stage=stage,score=fmt(b),dense=dense,elapsed_s=time.monotonic()-start,evaluations=model.calls)
        if all(x['min_slack_m']>0 for x in dense):
            survivors.append((dense[-1]['proxy_s'] + penalty(a),
                              a.copy(),stage))
        return diag
    diags=[checkpoint('initial')]
    # Multi-point shifts operate on continuous displacement amplitudes, never packet deletion.
    dirs=np.r_[np.eye(m),[(np.roll(np.eye(m)[i],-1)+2*np.eye(m)[i]+np.roll(np.eye(m)[i],1))/2 for i in range(m)],[(np.eye(m)[i]-np.roll(np.eye(m)[i],1)) for i in range(m)]]
    dirs[:,0]=0;dirs=dirs[np.max(np.abs(dirs),axis=1)>0]
    for j,step in enumerate([.025,.018,.012,.008,.005,.003,.0015,.00075]):
        for i in rng.permutation(len(dirs)):
            poll()
            direction=dirs[i]; cand=[]
            cutoff=cost
            for sign in (-1,1):
                u=np.clip(a+sign*step*direction,-.24,.24);c=objective(u,cutoff)
                cand.append((c,u));cutoff=min(cutoff,c)
            best=min(cand,key=lambda z:z[0])
            if best[0]<cost-1e-10:cost,a=best
        diags.append(checkpoint('sweep_'+str(j)))
    if not survivors: survivors=[(base_dense[-1]['proxy_s'],zero,'reference_only')]
    _,selected,stage=min(survivors,key=lambda x:x[0])
    final=checks[-1].eval(selected,True)
    return src, kn, selected, dict(
        reference_dense=base_dense, reference=fmt(base),
        selected_stage=stage, selected_dense=fmt(final), sweeps=diags,
        proven_losers_before_footprint=model.proven_losers,
        interpretation='Surrogate only; not a model lap, certificate or Unity result.',
    )


def _plant_geometry(repo):
    """Read only the seed parameters, avoiding a dependency on the optimizer CLI."""
    text = (repo/'f1tenth_mpc/src/unity_source_plant.cpp').read_text()
    values = []
    for name in ('kComForwardFromRearAxleM', 'kWheelbaseM'):
        match = re.search(r'constexpr double '+name+r'\s*=\s*([\d.eE+-]+)\s*;', text)
        if not match:
            raise ValueError(f'Could not read plant seed constant {name}')
        values.append(float(match[1]))
    return values


def initializer(src, knots, coefficients, scale, baseline, repo):
    """Return a geometry-and-clock warm start for exactly the existing hold count."""
    with np.load(baseline/'witness.npz',allow_pickle=False) as dat:
        x=dat['state'].copy();u=dat['controls'].copy();digest=str(dat['source_sha256'].item())
    with np.load(baseline/'source_trace.npz',allow_pickle=False) as dat:
        tr=dat['state']
    if not np.any(coefficients):
        return x,u,digest
    m=Spatial(src,knots,2048)
    base=m.eval(np.zeros_like(coefficients),True);g=m.eval(scale*coefficients,True)
    q=np.r_[m.q,src.length];time=np.arange(tr.shape[1])*.001;lt=np.interp(q,src.s,time)
    dt=np.diff(lt)
    # The clock factor contains the full proposed time law; geometry arm explicitly leaves clock untouched.
    ratio=g['ds']/base['ds']*(base['v']+np.roll(base['v'],-1))/(g['v']+np.roll(g['v'],-1))
    clocks=np.r_[0,np.cumsum(dt*ratio)];clocks*=lt[-1]/clocks[-1]
    packet_time=np.arange(u.shape[1]+1)*.025
    p0=np.interp(packet_time,time,src.s)
    ps=np.interp(packet_time,clocks,q)
    rt=dt/np.diff(clocks)
    sample=lambda val:np.interp(ps,q,np.r_[val,val[0]])
    # Make the interpolation correction relative to the zero-offset archive.
    exact_s=np.interp(packet_time,lt,q);ps=p0+(ps-exact_s)
    ps[0],ps[-1]=0,src.length
    told=np.interp(ps,src.s,time)
    xx=x.copy()
    for j in range(len(x)):
        xx[j]+=np.interp(told,time,tr[j])-np.interp(packet_time,time,tr[j])
    shift=g['xy']-base['xy'];da=np.angle(np.exp(1j*(g['yaw']-base['yaw'])))
    xx[0]+=sample(shift[:,0]);xx[1]+=sample(shift[:,1]);xx[2]+=sample(da)
    mid=lambda y:.5*(y+np.roll(y,1)); geomratio=g['ds']/base['ds'];vr=sample(mid(rt*geomratio));ratio_t=sample(mid(rt))
    rear,wheelbase=_plant_geometry(repo);prev=xx[5].copy()
    xx[3]*=vr;xx[5]=xx[5]*ratio_t+sample(mid(np.angle(np.exp(1j*(np.roll(da,-1)-da)))*rt/dt))
    xx[4]=(xx[4]-rear*prev)*vr+rear*xx[5]
    uu=np.empty_like(u);t=packet_time
    for j in range(2):uu[j]=np.interp(told[:-1],t,np.r_[u[j],u[j,0]])
    uu[0]+=sample(np.arctan(wheelbase*g['k'])-np.arctan(wheelbase*base['k']))[:-1]
    uu=np.clip(uu,[[-np.pi/6],[.001]],[[np.pi/6],[1.]])
    return xx,uu,digest
