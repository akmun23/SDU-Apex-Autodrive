"""Projected full-state shooting for fixed literal-duration knots."""
import math
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from optimizer_geos_footprint import PoseDomainError

UNIT=np.array([.018,.018,.018,.22,.025,.32, *([6.]*4), .002,.13,.025,.9,.025,.9,
               .044,*([.004]*4),.065,.025])
def need(ok,msg):
    if not ok:raise ValueError(msg)
def finite(v):
    a=np.asarray(v,dtype=float)
    need(np.isfinite(a).all(),'nonfinite array')
    return a
def fbytes(v):
    return finite(v).astype('<f8',copy=False).tobytes()

def condition(z,ns,raw,poll):
    # The first six coordinates are prescribed *only for this initializer*.
    z=z.copy()
    carry=z[0,6:21].copy()
    settling=[]
    for _ in range(3):
        start=carry.copy()
        for i,n in enumerate(ns):
            if not i%64:poll()
            z[i,6:21]=carry
            x=finite(raw([*z[i],n*.001])).reshape(21)
            carry=x[6:]
        settling.append(float(max(abs(carry-start)/UNIT[6:21])))
        if settling[-1]<1.e-7:break
    return z,settling

def cycle(z,winding=-1):
    x=z[:,:21].copy()
    y=np.vstack((x,x[:1]));y[-1,2]=y[0,2]+math.tau*winding
    return y

def admissible(z):
    return bool(z.ndim==2 and z.shape[1]==23 and np.isfinite(z).all() and
       (z[:,3]>=.35).all() and (z[:,3]<=16).all() and (abs(z[:,10])<=.1).all()
       and (abs(z[:,[12,14]])<=math.pi/3).all() and
       (abs(z[:,[16,21]])<=.52359877559829887308).all() and
       (z[:,22]>=.001).all() and (z[:,22]<=1.).all())

def residual(z,y,winding):
    # Last block targets first knot + exactly one negative yaw revolution.
    return y[:,:21]-cycle(z,winding)[1:]

def operator(d):
    # One row block per knot, with -I in the cyclic successor block.
    n=len(d)
    need(d.shape==(n,33,23),'block shape')
    b=d[:,:21,:]*(UNIT[None,None,:]/UNIT[None,:21,None])
    a=sparse.bsr_matrix((b,np.arange(n),np.arange(n+1)),shape=(21*n,23*n)).tocsr()
    row=np.arange(21*n)
    col=(row//21+1)%n*23+row%21
    return a-sparse.csr_matrix((np.ones(len(row)),(row,col)),shape=a.shape)

def anchors(y):
    # Row (i,j): endpoint or one of four literal prefix poses of hold i.
    return np.concatenate((y[:,None,:3],y[:,21:].reshape(len(y),4,3)),axis=1).reshape(-1,3)
GUIDE=.051
def clearance(road,y):
    a=anchors(y)
    return finite(road.footprint(a[:,:2],a[:,2])).reshape(len(a))

def wall_rows(d,y,c,road,guide=GUIDE):
    ids=np.flatnonzero(c<guide)
    if not len(ids):return None
    a=anchors(y)[ids]
    grad=[]
    for h in np.eye(3)*1.e-5:
        g=a+h;f=a-h
        grad.append((road.footprint(g[:,:2],g[:,2])-road.footprint(f[:,:2],f[:,2]))/2.e-5)
    g=finite(np.array(grad).T)
    ii,j=ids//5,ids%5
    k=np.where(j==0,0,21+3*(j-1))
    block=d[ii[:,None],k[:,None]+np.arange(3)[None,:],:]
    val=np.einsum('ij,ijk->ik',g,block)*UNIT/.01
    rows=np.repeat(np.arange(len(ids)),23)
    cols=(23*ii[:,None]+np.arange(23)).ravel()
    return sparse.csr_matrix((val.ravel(),(rows,cols)),shape=(len(ids),23*len(d)))

def residual_vector(e,c,guide=GUIDE):
    return np.r_[(e/UNIT[:21]).ravel(),(c[c<guide]-guide)/.01]

lo=np.full(23,-np.inf);hi=np.full(23,np.inf)
rack=.52359877559829887308
levels={3:(.35,16.),10:(-.1,.1),12:(-math.pi/3,math.pi/3),14:(-math.pi/3,math.pi/3),
        16:(-rack,rack),21:(-rack,rack),22:(.001,1.)}
for i,(a,b) in levels.items():lo[i],hi[i]=a,b

def correction(A,f,lam,z,poll):
    lower=((lo-z)/UNIT).ravel()
    upper=((hi-z)/UNIT).ravel()
    active=np.zeros(len(lower),np.int8)
    d=np.zeros_like(lower);fixed=np.zeros_like(d)
    converged=False
    for it in range(8):
        poll()
        F=A.multiply((active==0)[None,:]).tocsr()
        normal=(F@F.T).tocsc()
        normal.setdiag(normal.diagonal()+lam)
        dual=splu(normal,permc_spec='NATURAL').solve(f+A@fixed)
        d=fixed-F.T@dual
        if not np.isfinite(d).all():raise ValueError('nonfinite active bound direction')
        left=(d<lower)&(active==0)
        right=(d>upper)&(active==0)
        if np.any(left|right):
            active[left]=-1;active[right]=1
            fixed[left]=lower[left];fixed[right]=upper[right]
            continue
        if not np.any(active):
            converged=True
            break
        g=(A.T@(f+A@d))+lam*d
        release=((active==-1)&(g < -1e-8))|((active==1)&(g > 1e-8))
        if not np.any(release):
            converged=True
            break
        active[release]=0;fixed[release]=0.
    # A finite best trial is guarded by the exact nonlinear model evaluation
    # below; if the active loop reaches its cap this is not a QP optimality claim.
    unclipped=d.copy()
    d=np.clip(d,lower,upper)
    return d.reshape(-1,23)*UNIT,dict(active_rack=int(np.sum(active.reshape(-1,23)[:,16]!=0)),
        inner_sweeps=it+1,inner_converged=converged,max_inner_clip=float(np.max(np.abs(unclipped-d))))

def projection(z,model,road,poll,reserve,*,clearance_goal=None):
    guide=GUIDE if clearance_goal is None else clearance_goal
    threshold=.05 if clearance_goal is None else clearance_goal
    need(math.isfinite(guide) and guide>=.05,'clearance guide')
    assert admissible(z)
    z=z.copy();y=model.run(z);log=[];damping=1.e-7;why='bounded local stall'
    c=None
    while True:
        poll()
        if c is None:
            c=clearance(road,y)
        e=residual(z,y,road.winding);f=residual_vector(e,c,guide)
        cost=float(f@f);err=float(np.max(abs(e)/model.scale))
        info=dict(iteration=len(log),max_scaled=err,cost=cost,min_probe_m=float(c.min()),
                  peak_coordinate=int(np.argmax(abs(e)/model.scale)%21))
        log.append(info)
        if err<=1.e-10 and min(c)>=threshold:
            why='target local residual'
            break
        if reserve():
            why='proof reserve'
            break
        D=model.tangent(z,y);A=operator(D);W=wall_rows(D,y,c,road,guide)
        if W is not None:A=sparse.vstack((A,W),format='csr')
        accepted=False
        for reg in (damping,max(damping*1000.,1.e-4),max(damping*1.e5,.01)):
            dz,active_record=correction(A,f,reg,z,poll)
            for power in range(8):
                poll()
                v=z+dz/(2**power)
                # Roundoff only: direction itself was solved within the box.
                if (v<lo-1e-12).any() or (v>hi+1e-12).any():continue
                v=np.clip(v,lo,hi)
                if not admissible(v):continue
                try:value=model.run(v)
                except RuntimeError:continue
                try:
                    trial_c=clearance(road,value)
                    trial=residual_vector(residual(v,value,road.winding),trial_c,guide)
                except PoseDomainError:
                    info['out_of_scope_pose_trials']=info.get('out_of_scope_pose_trials',0)+1
                    continue
                if float(trial@trial)<cost*(1.-1.e-5/2**power):
                    info.update(step=2.**(-power),damping=reg,**active_record)
                    z,y,c=v,value,trial_c
                    damping=max(1.e-12,min(reg*.05,1.e-5))
                    accepted=True
                    break
            if accepted:break
        if not accepted:break
    return z,dict(stop=why,log=log,work=dict(model.stats))
