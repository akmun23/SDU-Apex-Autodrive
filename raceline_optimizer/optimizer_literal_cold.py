"""Clockwise map-only cold search using production plant and exact certification."""
import argparse
import hashlib
import json
import math
import os
import subprocess
from zipfile import BadZipFile
import time
from pathlib import Path
from types import SimpleNamespace
import casadi as ca
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

import optimizer_tire_envelope as tire_seed
from map_track import _FOOTPRINT_LOCAL
from optimizer_native_orbit import NativeOrbit,prepare_authority
from optimizer_closed_cells import IndexedRoad
from optimizer_geos_footprint import geos_footprint_session
from optimizer_variable_shooting import condition,cycle,admissible,projection
from optimizer_literal_kernel import LiteralPrefixKernel
from optimizer_spatial_proposal import propose
from optimizer_periodic_replay import SCALES
from optimizer_route_contract import ordered_crossings
from optimizer_variable_witness import load_fixture,make_fixture,save_fixture
from optimizer_exact_seam import rescue_recursive_seam
from optimizer_phase_search import fingerprint,polish_margin,search_floor

def seed(profile,target,dynamics,lim):
    X=profile[:,:2]
    assert np.array_equal(X[0],X[-1]) and len(X)>1000
    S=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(X,axis=0),axis=1))]
    spline=CubicSpline(S,X,bc_type='periodic')
    nod=np.arange(320)*S[-1]/320
    xy,d,dd=(spline(nod,k) for k in range(3))
    course=np.unwrap(np.arctan2(d[:,1],d[:,0]))
    k=(d[:,0]*dd[:,1]-d[:,1]*dd[:,0])/np.linalg.norm(d,axis=1)**3
    k=gaussian_filter1d(k,1.3,mode='wrap')
    w=np.minimum(9.3**2,8.5/np.maximum(abs(k),1.e-7))
    ds=np.linalg.norm(np.roll(xy,-1,axis=0)-xy,axis=1)
    for it in range(3):
        for i in range(len(nod)):w[(i+1)%len(nod)]=min(w[(i+1)%len(nod)],w[i]+10*ds[i])
        for i in reversed(range(len(nod))):w[i]=min(w[i],w[(i+1)%len(nod)]+14*ds[i])
    v=np.sqrt(w)
    if np.isfinite(profile[:,3]).all():
        curve_speed=CubicSpline(S,profile[:,3],bc_type='periodic')
        v=np.clip(curve_speed(nod),1.2,9.3)
    un=2*ds/(v+np.roll(v,-1)); factor=un.sum()/(target*.001)
    ns=tuple(map(int,np.diff(np.rint(np.r_[0.,np.cumsum(un)]*target/un.sum()).astype(int))))
    assert sum(ns)==target and min(ns)>=1
    v*=factor
    beta=-.01*k*v*v/8.5
    yaw=course-beta
    dt=np.asarray(ns)*.001
    heading_rate=np.diff(np.r_[yaw,yaw[0]-2*np.pi])/dt
    r=.5*(heading_rate+np.roll(heading_rate,1))
    u=v*np.cos(beta)
    vc=v*np.sin(beta)+.15532*r
    k_mid=.5*(k+np.roll(k,-1))
    unconstrained=np.arctan(.33*k_mid)
    steer=np.clip(unconstrained,-.52359877559829887308,.52359877559829887308)
    accel=(np.roll(u,-1)-u)/dt
    g=np.array([tire_seed.positive_throttle(lim,V,V/lim.radius,acc,h,1.,d)
        for V,acc,h,d in zip(u,accel,k_mid,dt,strict=True)])
    z=np.array([(*dynamics.initial_state(float(V),float(steer[i-1]),lim.radius),steer[i],g[i]) for i,V in enumerate(u)])
    z[:,:6]=np.column_stack([xy,yaw,u,vc,r])
    assert admissible(z)
    return z,ns,int(np.count_nonzero(unconstrained!=steer))


def advance(previous,N,target,lim):
    n=np.asarray(N,dtype=float); dt=n*.001
    u,v,r=previous[:,3:6].T
    mean=lambda f:.5*(f+np.roll(f,-1))
    diff=lambda f:(np.roll(f,-1)-f)/dt
    dx=diff(u)-mean(v)*mean(r)+lim.drag*mean(u)
    dy=diff(v)+mean(u)*mean(r)
    head=.33+.67*np.maximum(0.,1.-np.hypot(dx/lim.ax,dy/lim.ay))
    head=gaussian_filter1d(head,1.3,mode='wrap')
    capacity=(n-1)*head
    ideal=n-(sum(N)-target)*capacity/capacity.sum()
    if min(ideal)<1.:return None
    ns=tuple(map(int,np.diff(np.rint(np.r_[0.,np.cumsum(ideal)]).astype(int))))
    assert sum(ns)==target and min(ns)>=1
    rate=(n+np.roll(n,1))/(ideal+np.roll(ideal,1))
    z=previous.copy()
    z[:,3:10]*=np.minimum(rate,16./z[:,3])[:,None]
    def tf(x,h):
        a=(np.roll(x[:,3],-1)-x[:,3])/h
        return np.array([tire_seed.positive_throttle(lim,U,H,A,K,1.,T)
             for U,H,A,K,T in zip(x[:,3],np.mean(x[:,6:10],axis=1),a,x[:,5]/x[:,3],h,strict=True)])
    z[:,22]=np.clip(z[:,22]+tf(z,np.asarray(ns)*.001)-tf(previous,dt),.001,1.)
    return (z,ns,0) if admissible(z) else None

def resume_first_cut(lap_ms, remaining_s, adaptive_phases):
    """In shorter adaptive runs, spend the first solve on a one-tick cut.

    Allow time for a distinct schedule or the margin branch instead of
    exhausting the short speed window on successive large-cut retries.
    The standard CLI and adaptive runs with more time keep the usual cut.
    """
    return 1 if adaptive_phases and remaining_s<145. else max(1,min(10,lap_ms//1000))


def save_durable_witness(dst, witness):
    """Publish a complete file exclusively; interruption cannot expose a partial witness."""
    tmp=dst.with_suffix('.tmp')
    try:
        save_fixture(tmp,witness,scales=SCALES)
        with tmp.open('rb') as stream:
            os.fsync(stream.fileno())
        os.link(tmp,dst)
    finally:
        tmp.unlink(missing_ok=True)
    fd=os.open(dst.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def run(repo,image,metadata,output,direction,selected_route_id,budget_s,resume_witness=None,workers=1,adaptive_phases=False):
    start=time.monotonic()
    if not math.isfinite(budget_s) or not 1<=budget_s<=3600:
        raise ValueError('invalid wall clock budget')
    if type(workers) is not int or not 1<=workers<=16:
        raise ValueError('workers must be an integer in [1,16]')
    output=Path(output)
    output.mkdir(mode=0o700,parents=False,exist_ok=False)
    paid=lambda:time.monotonic()-start
    def poll():
        if paid()>=budget_s:
            raise TimeoutError('native optional search budget exhausted')
    best=None
    best_margin=None
    accepted_witness=None
    accepted_proof=None
    floor_clock=None
    floor_paid=1.e-6
    floor_censored=False
    failure=None
    stop='search exhausted'
    log_path=output/'run.jsonl'
    def record(event,value):
        line=json.dumps(dict(event=event,**value),allow_nan=False)
        with log_path.open('a',encoding='utf-8') as stream:
            stream.write(line+'\n')
            stream.flush()
        print(line,flush=True)
    def save_proof(witness, checked, kind='orbit'):
        proof_paid=paid()
        dst=output/f'practice-{kind}-{sum(witness.ticks)}.npz'
        save_durable_witness(dst,witness)
        return dict(lap_s=checked['lap_s'], extra_mm=checked['extra_mm'],
                    trace_sha=hashlib.sha256(np.asarray(checked['trace'],dtype='<f8').tobytes()).hexdigest(),
                    witness=dst.name,witness_sha=hashlib.sha256(dst.read_bytes()).hexdigest(),
                    proof_paid_s=proof_paid,paid_s=paid())

    def save_margin(witness, checked):
        nonlocal best_margin
        if best_margin is not None and checked['extra_mm']<=best_margin['extra_mm']:
            return
        identity=hashlib.sha256(np.asarray(checked['trace'],dtype='<f8').tobytes()).hexdigest()[:16]
        best_margin=save_proof(witness,checked,f'margin-{identity}')
        record('verified_margin',best_margin)

    def save_speed(witness, checked):
        nonlocal best,best_margin
        ms=sum(witness.ticks)
        if best is not None and (ms>round(best['lap_s']*1000)
                or (ms==round(best['lap_s']*1000) and checked['extra_mm']<=best['extra_mm'])):
            return
        suffix=f"adaptive-{hashlib.sha256(np.asarray(checked['trace'],dtype='<f8').tobytes()).hexdigest()[:16]}"
        best=save_proof(witness,checked,suffix)
        best_margin=None
        record('verified_speed',best)

    try:
        poll()
        authority=prepare_authority(image,metadata,direction=direction,selected_route_id=selected_route_id)
        plant=NativeOrbit(repo,output/'native-cache')
        lim=tire_seed.limits(repo)
        grid=authority.grid
        lo,hi=_FOOTPRINT_LOCAL.min(axis=0),_FOOTPRINT_LOCAL.max(axis=0)
        body=tuple(map(float,(lo[0],hi[0],lo[1],hi[1])))
        h,w=grid.image.shape
        ii,jj=np.where(~grid.free)
        sat=IndexedRoad(w,h,grid.resolution,grid.origin,grid.yaw,
                        tuple((int(j),h-1-int(i)) for i,j in zip(ii,jj,strict=True)),body)
        cross=lambda p:ordered_crossings(p,authority.route.gates)
        with geos_footprint_session(grid.free,grid.resolution,grid.origin,grid.yaw,body,binary_candidates=True) as wall:
            road=SimpleNamespace(winding=authority.route.winding,gates=authority.route.gates,footprint=wall)
            if resume_witness is None:
                profile,score,signature=propose(authority,wall,sat,lim,cross,poll,lambda:budget_s-paid())
                record('proposal',dict(score=score,profile_sha=signature,paid_s=paid()))
                proxy_ms=1000.*score
                target=int(np.ceil(1.32*proxy_ms/50.))*50
                cut=max(10,int(np.rint(target*.04/10.))*10)
                parent=None;ns=None
            else:
                resume=Path(resume_witness)
                rec=load_fixture(resume,expected_map=authority.map_digest,
                    expected_route=authority.route.sha256,expected_model=plant.digest,
                    expected_winding=authority.route.winding,scales=SCALES)
                # Filename, tick count, and any prior log are never sufficient.
                # Treat as a candidate until fresh replay succeeds.
                proof=plant.prove(rec,authority,poll=poll)
                proof_paid=paid()
                poll()
                ns=rec.ticks
                parent=np.column_stack((np.asarray(rec.knots)[:-1],rec.commands))
                cut=resume_first_cut(sum(ns),budget_s-paid(),adaptive_phases)
                target=sum(ns)-cut
                accepted_witness,accepted_proof=rec,proof
                best=save_proof(rec,proof)
                best['proof_paid_s']=proof_paid
                record('resume',dict(baseline=best,target_ms=target))
            for _ in range(50):
                begin=paid()
                # Save time for clearance at a good verified speed even when
                # speed search stays productive all the way to the deadline.
                margin_window=min(62.,max(0.,budget_s*.20))
                if (adaptive_phases and accepted_witness is not None
                        and budget_s>=95. and margin_window+6>budget_s-begin>=12.):
                    record('phase',dict(phase='margin',reason='reserved end-of-run margin polish',
                                        lap_ms=sum(accepted_witness.ticks)))
                    polish_margin(accepted_witness,accepted_proof,plant,authority,road,poll,
                                  budget_s-paid()-3.,record,save_margin,workers)
                    stop='final fixed-clock margin phase'
                    break
                if begin>=budget_s-6:
                    stop='search budget reserve'
                    break
                if cut<1:
                    if not adaptive_phases or accepted_witness is None:
                        stop='smallest literal cut exhausted'
                        break
                    target=sum(accepted_witness.ticks)-1
                    improved,_=search_floor(accepted_witness,accepted_proof,best['trace_sha'],
                                            floor_clock,floor_paid,floor_censored,
                                            plant,authority,road,poll,lambda:budget_s-paid(),
                                            record,save_margin,save_speed,workers)
                    if improved is None:
                        stop='no further proof in tested speed and margin candidates'
                        break
                    accepted_witness,accepted_proof=improved
                    ns=accepted_witness.ticks
                    parent=np.column_stack((accepted_witness.knots[:-1],accepted_witness.commands))
                    cut=1;target=sum(ns)-cut;floor_clock=None
                    continue
                init_start=paid()
                warm=advance(parent,ns,target,lim) if parent is not None else None
                if warm is None and parent is not None:
                    cut//=2
                    target=sum(ns)-cut
                    continue
                z,N,_=warm if warm is not None else seed(profile,target,plant,lim)
                k=LiteralPrefixKernel(ca,plant.library,N,SCALES,admissible,workers=workers)
                z,_=condition(z,N,k.raw,poll)
                solve_start=paid()
                cap=35. if parent is None else (51. if cut<=80 else 45.)
                reserve_margin=adaptive_phases and accepted_witness is not None and budget_s>=95.
                speed_limit=budget_s-(margin_window+4. if reserve_margin else 2.)
                q,info=projection(z,k,road,poll,reserve=lambda:paid()>=speed_limit or paid()-begin>=cap)
                proof_start=paid()
                end=info['log'][-1]
                row=dict(target_ms=target,cut_ms=cut,last_defect=end['max_scaled'],solver=info['stop'],iterations=len(info['log']))
                checked=None
                if row['last_defect']<=1.e-5:
                    witness=make_fixture(N,q[:,21:],cycle(q,road.winding),winding=road.winding,
                        map_sha256=authority.map_digest,route_sha256=authority.route.sha256,
                        model_sha256=plant.digest,scales=SCALES)
                    try:
                        checked=plant.prove(witness,authority,poll=poll)
                    except (ValueError,RuntimeError) as err:
                        row['refused']=str(err)
                        if (adaptive_phases and isinstance(err,ValueError)
                                and str(err)=='recursive seam' and speed_limit-paid()>=5.):
                            rescued=rescue_recursive_seam(plant,authority,road,witness,poll,
                                                          record,seconds=speed_limit-paid())
                            if rescued is not None:
                                witness,checked=rescued
                                q=np.column_stack((witness.knots[:-1],witness.commands))
                                row['initial_proof_refusal']=row.pop('refused')
                                row['repaired_recursive_seam']=True
                proof_paid=paid()
                if checked is not None and proof_paid<=budget_s:
                    best=save_proof(witness,checked);best_margin=None
                    accepted_witness,accepted_proof=witness,checked
                    row['verified']={k:v for k,v in best.items() if k not in ('proof_paid_s','paid_s')}
                    parent,ns=q,N
                    floor_clock=None
                elif parent is not None and cut==1:
                    floor_clock=fingerprint(N)
                    floor_paid=max(1.e-6,proof_paid-begin)
                    floor_censored=info['stop']=='proof reserve'
                row['timing_s']=dict(initialize=solve_start-init_start,project=proof_start-solve_start,
                                     proof=proof_paid-proof_start)
                row['projection_work']=info['work']
                row['paid_s']=paid()
                record('candidate',row)
                if parent is None:
                    target+=max(20,cut)
                    if target>1.8*proxy_ms:
                        stop='no admissible initial lap'
                        break
                elif 'verified' in row:
                    margin=checked['extra_mm']
                    if margin<3.:cut=min(cut,80)
                    elif margin<8.:cut=min(cut,150)
                    elif paid()-begin<6.:cut=min(250,max(cut,int(.035*sum(ns))))
                    elif paid()-begin>20.:cut=max(1,int(.75*cut))
                    target=sum(ns)-cut
                else:
                    cut//=2
                    target=sum(ns)-cut
    except TimeoutError:
        stop='search budget'
    except (ValueError,RuntimeError,AssertionError,OSError,BadZipFile,EOFError,subprocess.SubprocessError) as exc:
        # Keep prior durable verified witnesses; distinguish unexpected errors
        # from a valid search result in both terminal JSON and exit status.
        failure=str(exc)
        stop='search error'
    result=dict(best=best,paid_s=paid(),stop=stop,failure=failure,
                budget_s=budget_s,workers=workers,best_same_time_margin=best_margin,last_target_ms=target if 'target' in locals() else None)
    tmp=output/'run-summary.json.tmp'
    with tmp.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp,output/'run-summary.json')
    fd=os.open(output,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    record('complete',result)
    if failure is not None:return 2
    return 0 if best is not None else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--map',type=Path,required=True,help='ROS map YAML path')
    parser.add_argument('--output-dir',type=Path,required=True,help='new output directory')
    parser.add_argument('--direction',choices=('clockwise',),required=True)
    parser.add_argument('--route-id')
    parser.add_argument('--budget-s',type=float,default=600.)
    parser.add_argument('--workers',type=int,default=1,help='native evaluation workers (parallel within a candidate, not BLAS threads)')
    parser.add_argument('--resume-witness',type=Path,help='freshly verify and continue a saved orbit from this map and native model')
    parser.add_argument('--adaptive-phases',action='store_true',help='experimental automatic speed and fixed-clock margin exploration')
    args=parser.parse_args()
    import yaml
    md=args.map.resolve(strict=True)
    cfg=yaml.safe_load(md.read_text())
    image=(md.parent/cfg['image']).resolve(strict=True)
    return run(args.repo_root.resolve(strict=True),image,md,args.output_dir,
               args.direction,args.route_id,args.budget_s,args.resume_witness,args.workers,args.adaptive_phases)


if __name__=='__main__':raise SystemExit(main())
