from types import SimpleNamespace
import numpy as np
import pytest

import optimizer_phase_search as phases


def proof(clock=24, marker=0):
    return {'trace':np.full((clock+1,21),marker,dtype=float),
            'lap_s':.001*clock,'extra_mm':.2,
            'gate_events':((.5,0),(6.5,1),(12.5,2),(18.5,3)),
            'clearance_profile':{'sectors':[{'p10_mm':1.+i} for i in range(4)]}}


def witness(ticks=(4,)*6):
    return SimpleNamespace(ticks=ticks,knots=np.zeros((len(ticks)+1,21)),
                           commands=np.full((len(ticks),2),.2))


def test_regional_guide_keeps_other_sectors_at_floor():
    ticks=(3,)*8
    soft=phases.regional_guide(ticks,proof(),2,.5)
    assert np.flatnonzero(soft>.05).tolist()==[4,5]
    assert soft[4]==pytest.approx(.0535)
    assert min(soft)==.05


def test_tail_margin_guide_requests_relative_improvement_in_weak_sectors():
    sample=proof()
    sample['clearance_extra_mm']=np.linspace(0.9,18.,25)
    ticks=(3,)*8
    guide=phases.tail_margin_guide(ticks,sample,2.8)
    marked=np.flatnonzero(guide>.05)
    assert marked.tolist()==[0,1,2,3]
    assert guide[0]==pytest.approx(.05+.001*(np.quantile(sample['clearance_extra_mm'][:4],.2)+2.8*np.exp(-max(np.quantile(sample['clearance_extra_mm'][:4],.2)-1.,0.)/2.5)))
    assert np.unique(guide[marked]).size==4
    assert min(guide)==.05
    sample['clearance_extra_mm']=np.ones(24)
    with pytest.raises(ValueError):
        phases.tail_margin_guide(ticks,sample,2.8)


def test_portfolio_rotates_after_local_failure_and_saves_regional_candidate(monkeypatch):
    logs=[]; saved=[]; distributed=[]; init=witness()
    verify=proof(); retimed=witness((4,4,4,4,4,3))
    def propose_margin(*args,**kwargs):return None
    monkeypatch.setattr(phases,'rigid_margin_candidate',propose_margin)
    monkeypatch.setattr(phases,'LiteralPrefixKernel',lambda *a,**k:SimpleNamespace(raw=None))
    monkeypatch.setattr(phases.ca,'external',lambda *a:None)
    monkeypatch.setattr(phases,'condition',lambda q,*a:q)
    # First speed candidates stall, second family finds a new schedule later.
    state={'speed':0,'floor':0,'regional':0}
    def make(q,N,*args):return retimed if sum(N)==23 else init
    monkeypatch.setattr(phases,'_fixture',make)
    def project(q,k,road,poll,reserve,**opts):
        if 'wall_guide_by_hold' in opts:
            state['regional']+=1
            return q,{'last_defect':0.,'solver':'exact'}
        if 'clearance_goal' in opts:
            state['floor']+=1
            return q,{'last_defect':1.,'solver':'natural stall'}
        state['speed']+=1
        return q,{'last_defect':1. if state['speed']<5 else 0.,'solver':'natural stall'}
    monkeypatch.setattr(phases,'projection',project)
    def proposal(q,ticks,*unused):
        return q,retimed.ticks,{'fingerprint':str(state['speed'])}
    monkeypatch.setattr(phases,'alternative_one_tick',proposal)
    monkeypatch.setattr(phases,'alternative_transfer',proposal)
    monkeypatch.setattr(phases,'wider_transfer',lambda *a,**k:proposal(*a))
    def prove(w,*a,**k):
        if w is retimed:return w,proof(23,30)
        x=proof(24,3+state['regional'])
        x['clearance_profile']['sectors'][2]['p10_mm']+=state['regional']
        return w,x
    monkeypatch.setattr(phases,'_prove',prove)
    out,_=phases.search_floor(init,verify,phases.trace_identity(verify),None,1.,False,
        SimpleNamespace(library='test'),None,SimpleNamespace(footprint=None,gates=None),lambda:None,lambda:30.,
        lambda e,d:logs.append((e,d)),lambda *a:None,lambda w,p:saved.append(w),1,
        store_distributed=lambda w,p,s:distributed.append((w,p,s)))
    assert out[0] is retimed and saved==[retimed]
    assert distributed and distributed[0][2]==[2]
    assert distributed[0][1]['extra_mm']==verify['extra_mm']
    assert {'sector-transfer','single-hold'}<={d['family'] for e,d in logs if e=='speed_retry'}
    assert state['floor']>=1 and state['regional']>=1


def test_budget_censor_is_not_exhaustion(monkeypatch):
    logs=[]; ref=witness()
    monkeypatch.setattr(phases,'rigid_margin_candidate',lambda *a,**k:None)
    left=iter([10.,1.])
    # Explicit timeout while trying a new policy is distinct from exhausting it.
    monkeypatch.setattr(phases.ca,'external',lambda *a:None)
    def timeout(*args,**kw):raise TimeoutError()
    monkeypatch.setattr(phases,'wider_transfer',timeout)
    best,_=phases.search_floor(ref,proof(),phases.trace_identity(proof()),None,1.,False,
        SimpleNamespace(library='test'),None,SimpleNamespace(footprint=None,gates=None),lambda:None,lambda:next(left),
        lambda e,d:logs.append((e,d)),lambda *a:None,lambda *a:None,1)
    assert best is None
    assert logs[-1][1]['reason']=='search budget exhausted during portfolio'


def test_resume_only_remembers_completed_probes_for_same_verified_seed(tmp_path):
    import json
    p=tmp_path/'run.jsonl'
    p.write_text('\n'.join(json.dumps(x) for x in [
        dict(event='speed_retry',parent='same',target_ms=23,outcome='resolved',fingerprint='a'*64,signed_sectors=[3,1]),
        dict(event='speed_retry',parent='same',target_ms=23,outcome='censored',fingerprint='b'*64,signed_sectors=[1,3]),
        dict(event='speed_retry',parent='other',target_ms=23,outcome='resolved',fingerprint='c'*64),
        dict(event='margin_retry',parent='same',lap_ms=24,outcome='resolved',family='regional',sector=2,goal_gain_mm=.5),
        dict(event='margin_retry',parent='same',lap_ms=24,outcome='proved',family='regional',sector=3,goal_gain_mm=.5),
        dict(event='speed_retry',parent='same',target_ms=23,outcome='proved',fingerprint='d'*64),
        dict(event='margin_retry',parent='same',lap_ms=24,outcome='censored',family='regional',sector=1,goal_gain_mm=.5),
        dict(event='margin_retry',parent='same',lap_ms=24,outcome='resolved',family='regional-tail',sector=None,goal_gain_mm=2.8),
    ])+'\nmalformed\n')
    pairs=set()
    assert phases.restored_attempts(p,'same',24,pairs)==({'a'*64},{('same','regional',2,.5),('same','regional-tail',None,2.8)})
    assert pairs=={(3,1)}


def test_multi_hold_transfer_changes_two_distinct_sectors_without_duplicate():
    from optimizer_alternative_timing import alternative_transfer,wider_transfer
    class Raw:
        def __call__(self,row):
            y=np.asarray(row[:21]).copy()
            y[0]+=row[23]*(1.+row[21])
            y[1]+=row[23]*row[22]
            return y

        def jacobian(self):
            def jac(row,out):
                J=np.zeros((21,24))
                J[0,21]=J[1,22]=row[23]
                return J
            return jac
    q=np.zeros((8,23));q[:,22]=.2
    ticks=(3,)*8;sectors=np.arange(8)//2
    first=alternative_transfer(q,ticks,sectors,Raw(),set(),lambda:None)
    assert first is not None
    proposal,clock,meta=first
    ix,jx=meta['holds']
    assert sectors[ix]!=sectors[jx]
    assert sum(clock)==sum(ticks)-1 and min(clock)>=1
    assert (clock[ix]-ticks[ix],clock[jx]-ticks[jx])==(-2,1)
    assert np.min(proposal[:,22])>=.001
    second=alternative_transfer(q,ticks,sectors,Raw(),{meta['fingerprint']},lambda:None)
    assert second[2]['fingerprint']!=meta['fingerprint']
    ticks=(5,)*8
    for give in (2,3):
        q1,n1,a=wider_transfer(q,ticks,sectors,Raw(),set(),lambda:None,give=give)
        assert tuple(a['changes_ms'])==(-give-1,give)
        assert sum(n1)==39 and min(n1)>=1 and min(q1[:,22])>=.001
        q2,n2,b=wider_transfer(q,ticks,sectors,Raw(),{a['fingerprint']},lambda:None,give=give,
                                used_pairs={tuple(a['signed_sectors'])})
        assert n2!=n1 and b['signed_sectors']!=a['signed_sectors']


def test_wide_speed_requires_proof_after_natural_near_closure(monkeypatch):
    logs=[]; saved=[]
    init=witness()
    retimed=witness((1,6,4,4,4,4))
    rotated=witness((4,4,4,4,1,6))
    result=proof(23,2)
    ref=proof()
    monkeypatch.setattr(phases,'rigid_margin_candidate',lambda *a,**k:None)
    monkeypatch.setattr(phases,'LiteralPrefixKernel',lambda *a,**k:SimpleNamespace(raw=None))
    monkeypatch.setattr(phases.ca,'external',lambda *a:None)
    monkeypatch.setattr(phases,'condition',lambda q,*a:q)
    monkeypatch.setattr(phases,'wider_transfer',lambda q,*a,**k:(q,retimed.ticks,
                        {'fingerprint':'new','signed_sectors':[0,1]}))
    monkeypatch.setattr(phases,'projection',lambda q,*a,**kw:(q,{'solver':'bounded local stall',
                         'last_defect':4.*phases.TOL}))
    monkeypatch.setattr(phases,'_fixture',lambda q,N,*a:retimed if N==retimed.ticks else init)
    def rescue(plant,authority,road,draft,poll,remaining,emit):
        assert draft is retimed and not saved
        return rotated,result
    monkeypatch.setattr(phases,'rescue_joint_seam',rescue)
    best,_=phases.search_floor(init,ref,phases.trace_identity(ref),None,1.,False,
        SimpleNamespace(library='test'),None,SimpleNamespace(footprint=None,gates=None),lambda:None,
        lambda:30.,lambda e,d:logs.append((e,d)),lambda *a:None,lambda w,p:saved.append((w,p)),1)
    assert best==(rotated,result) and saved==[best]
    assert logs[-1][1]['repaired_joint_seam']
    assert logs[-1][1]['fingerprint']=='new'


def test_progress_checkpoint_refusal_keeps_iterating(monkeypatch):
    logs=[]; saved=[]; calls=[]
    init=witness()
    retimed=witness((1,6,4,4,4,4))
    result=proof(23,2)
    ref=proof()
    monkeypatch.setattr(phases,'rigid_margin_candidate',lambda *a,**k:None)
    monkeypatch.setattr(phases,'LiteralPrefixKernel',lambda *a,**k:SimpleNamespace(raw=None))
    monkeypatch.setattr(phases.ca,'external',lambda *a:None)
    monkeypatch.setattr(phases,'condition',lambda q,*a:q)
    monkeypatch.setattr(phases,'wider_transfer',lambda q,*a,**k:(q,retimed.ticks,
                        {'fingerprint':'new','signed_sectors':[0,1]}))
    def project(q,k,road,poll,reserve,*,try_qualify):
        assert not try_qualify(q,8.*phases.TOL)
        assert not try_qualify(q+1,7.*phases.TOL)
        assert try_qualify(q+2,4.*phases.TOL)
        return q+2,{'solver':'qualified progress checkpoint','last_defect':4.*phases.TOL}
    monkeypatch.setattr(phases,'projection',project)
    monkeypatch.setattr(phases,'_fixture',lambda q,N,*a:retimed)
    def rescue(plant,authority,road,draft,poll,remaining,emit):
        assert draft is retimed and not saved
        calls.append(draft)
        return (retimed,result) if len(calls)==2 else None
    monkeypatch.setattr(phases,'rescue_joint_seam',rescue)
    best,_=phases.search_floor(init,ref,phases.trace_identity(ref),None,1.,False,
        SimpleNamespace(library='test'),None,SimpleNamespace(footprint=None,gates=None),lambda:None,
        lambda:30.,lambda e,d:logs.append((e,d)),lambda *a:None,lambda w,p:saved.append((w,p)),1)
    assert best==(retimed,result) and saved==[best]
    assert len(calls)==2
    assert [d['defect'] for e,d in logs if e=='speed_joint_probe']==[8.*phases.TOL,4.*phases.TOL]


def test_real_projection_keeps_iterate_and_convergence_after_unqualified_checkpoint(monkeypatch):
    import optimizer_variable_shooting as vs
    road=SimpleNamespace(winding=-1,footprint=lambda xy,yaw:np.full(len(yaw),.08))
    z=np.zeros((1,23));z[0,3]=1.;z[0,22]=.2;z[0,0]=1.e-7
    model=SimpleNamespace(run=lambda q:np.zeros((1,33)),tangent=lambda z,y:None)
    def residual(z,y,winding):
        r=np.zeros((1,21));r[0,0]=z[0,0]
        return r
    def correction(A,f,reg,z,poll):
        dz=np.zeros_like(z);dz[0,0]=-z[0,0]
        return dz
    monkeypatch.setattr(vs,'residual',residual)
    monkeypatch.setattr(vs,'operator',lambda D:None)
    monkeypatch.setattr(vs,'correction',correction)
    visited=[]
    result,info=vs.projection(z,model,road,lambda:None,lambda:False,
              try_qualify=lambda q,err:(visited.append((q.copy(),err)) or False))
    expected,base=vs.projection(z,model,road,lambda:None,lambda:False)
    assert len(visited)==1 and np.array_equal(visited[0][0],z)
    assert np.array_equal(result,expected) and info==base
    assert info['solver']=='target local residual'


def test_earlier_probe_failure_does_not_skip_original_checkpoint(monkeypatch):
    logs=[]; saved=[]; calls=[]
    init=witness()
    retimed=witness((1,6,4,4,4,4))
    result=proof(23,2)
    ref=proof()
    monkeypatch.setattr(phases,'rigid_margin_candidate',lambda *a,**k:None)
    monkeypatch.setattr(phases,'LiteralPrefixKernel',lambda *a,**k:SimpleNamespace(raw=None))
    monkeypatch.setattr(phases.ca,'external',lambda *a:None)
    monkeypatch.setattr(phases,'condition',lambda q,*a:q)
    monkeypatch.setattr(phases,'wider_transfer',lambda q,*a,**k:(q,retimed.ticks,
                        {'fingerprint':'new','signed_sectors':[0,1]}))
    def project(q,k,road,poll,reserve,*,try_qualify):
        assert not try_qualify(q,13.*phases.TOL)
        assert not try_qualify(q+1,12.*phases.TOL)
        assert not try_qualify(q+2,9.*phases.TOL)
        assert try_qualify(q+3,8.*phases.TOL)
        return q+3,{'solver':'qualified progress checkpoint','last_defect':8.*phases.TOL}
    monkeypatch.setattr(phases,'projection',project)
    monkeypatch.setattr(phases,'_fixture',lambda q,N,*a:retimed)
    def rescue(plant,authority,road,draft,poll,remaining,emit,*,max_origins=3):
        assert draft is retimed and not saved
        calls.append(max_origins)
        return (retimed,result) if len(calls)==2 else None
    monkeypatch.setattr(phases,'rescue_joint_seam',rescue)
    best,_=phases.search_floor(init,ref,phases.trace_identity(ref),None,1.,False,
        SimpleNamespace(library='test'),None,SimpleNamespace(footprint=None,gates=None),lambda:None,
        lambda:30.,lambda e,d:logs.append((e,d)),lambda *a:None,lambda w,p:saved.append((w,p)),1)
    assert best==(retimed,result) and saved==[best]
    assert calls==[1,3]
    assert [d.get('early',False) for e,d in logs if e=='speed_joint_probe']==[True,False]


def test_hard_timeout_saves_last_accepted_and_resume_reproves(monkeypatch,tmp_path):
    logs=[]; promoted=[]
    init=witness()
    ref=proof()
    parent=phases.trace_identity(ref)
    retimed=witness((1,4,6,4,4,4))
    fp=phases.fingerprint(retimed.ticks)
    trial_proof=proof(23,2)
    accepted=np.c_[init.knots[:-1],init.commands]
    accepted[:,3]=.8
    accepted[:,0]=.123
    plant=SimpleNamespace(library='test',digest='a'*64)
    authority=SimpleNamespace(map_digest='b'*64,route=SimpleNamespace(sha256='c'*64))
    road=SimpleNamespace(footprint=None,gates=None)
    monkeypatch.setattr(phases,'rigid_margin_candidate',lambda *a,**k:None)
    monkeypatch.setattr(phases,'LiteralPrefixKernel',lambda *a,**k:SimpleNamespace(raw=None))
    monkeypatch.setattr(phases.ca,'external',lambda *a:None)
    monkeypatch.setattr(phases,'condition',lambda q,*a:q)
    monkeypatch.setattr(phases,'wider_transfer',lambda q,*a,**k:(q,retimed.ticks,
                        {'fingerprint':fp,'signed_sectors':[0,1]}))
    def hard_stop(q,*a,remember,**k):
        remember(accepted)
        # This change models a trial that was never accepted.
        q[0,0]=99.
        raise TimeoutError()
    monkeypatch.setattr(phases,'projection',hard_stop)
    run=tmp_path/'old';run.mkdir()
    def execute(folder,previous_log=None):
        return phases.search_floor(init,ref,parent,None,1.,False,plant,authority,road,
            lambda:None,lambda:30.,lambda e,d:logs.append((e,d)),lambda *a:None,
            lambda w,p:promoted.append((w,p)),1,pending_dir=folder,previous_log=previous_log)
    best,_=execute(run/'pending')
    assert best is None and not promoted
    assert len(list((run/'pending').glob('*.pending.npz')))==1

    def already_warm(q,*a,**k):
        assert np.array_equal(q,accepted)
        return q,{'solver':'target local residual','last_defect':0.}
    def prove(w,*a,**k):
        assert w is retimed and not promoted
        return w,trial_proof
    monkeypatch.setattr(phases,'projection',already_warm)
    monkeypatch.setattr(phases,'_fixture',lambda q,N,*a:retimed)
    monkeypatch.setattr(phases,'_prove',prove)
    best,_=execute(tmp_path/'pending',previous_log=run/'run.jsonl')
    assert best==(retimed,trial_proof) and promoted==[best]
    assert {'pending_saved','pending_resume'}<={e for e,d in logs}

    # A second interruption can occur before any ordinary portfolio turn.
    # It must preserve the newer draft and still return a censored summary.
    promoted.clear()
    def second_censor(q,*a,remember,**k):
        assert np.array_equal(q,accepted)
        q=q.copy()
        q[0,0]=.456
        remember(q)
        raise TimeoutError()
    monkeypatch.setattr(phases,'projection',second_censor)
    next_folder=tmp_path/'second-pending'
    best,_=execute(next_folder,previous_log=run/'run.jsonl')
    assert best is None and not promoted
    assert logs[-1][1]['reason']=='search budget exhausted during portfolio'
    assert logs[-1][1]['portfolio_turns']==0
    assert len(list(next_folder.glob('*.pending.npz')))==1


def test_margin_hard_timeout_resumes_before_fresh_margin_or_speed(monkeypatch,tmp_path):
    logs=[]; promoted=[]
    init=witness()
    ref=proof()
    parent=phases.trace_identity(ref)
    better=proof(24,2);better['extra_mm']=.75
    accepted=np.c_[init.knots[:-1],init.commands]
    accepted[:,3]=.8
    accepted[:,0]=.123
    plant=SimpleNamespace(library='test',digest='a'*64)
    authority=SimpleNamespace(map_digest='b'*64,route=SimpleNamespace(sha256='c'*64))
    road=SimpleNamespace(footprint=None,gates=None)
    monkeypatch.setattr(phases,'rigid_margin_candidate',lambda *a,**k:None)
    monkeypatch.setattr(phases,'LiteralPrefixKernel',lambda *a,**k:SimpleNamespace(raw=None))
    monkeypatch.setattr(phases.ca,'external',lambda *a:None)
    monkeypatch.setattr(phases,'wider_transfer',lambda *a,**k:None)
    monkeypatch.setattr(phases,'alternative_transfer',lambda *a,**k:None)
    monkeypatch.setattr(phases,'alternative_one_tick',lambda *a,**k:None)
    def hard_stop(q,*a,remember,clearance_goal,observe):
        assert np.isclose(clearance_goal,.0507)
        remember(accepted)
        q[0,0]=99.
        raise TimeoutError()
    monkeypatch.setattr(phases,'projection',hard_stop)
    run=tmp_path/'old';run.mkdir()
    def execute(folder,previous_log=None):
        def emit(e,d):
            nonlocal done
            logs.append((e,d))
            if e=='margin_retry' and d['outcome']=='proved':done=True
        done=False
        return phases.search_floor(init,ref,parent,None,1.,False,plant,authority,road,
            lambda:None,lambda:0. if done else 30.,emit,
            lambda w,p:promoted.append((w,p)),lambda *a:None,1,
            pending_dir=folder,previous_log=previous_log)
    best,safer=execute(run/'pending')
    assert best is None and safer is None and not promoted
    assert len(list((run/'pending').glob('margin-*.pending.npz')))==1

    def already_warm(q,*a,clearance_goal,**k):
        assert np.array_equal(q,accepted)
        assert np.isclose(clearance_goal,.0507)
        return q,{'solver':'target local residual','last_defect':0.}
    def prove(w,*a,**k):
        assert w is init and not promoted
        return w,better
    monkeypatch.setattr(phases,'projection',already_warm)
    monkeypatch.setattr(phases,'_fixture',lambda q,N,*a:init)
    monkeypatch.setattr(phases,'_prove',prove)
    best,safer=execute(tmp_path/'pending',previous_log=run/'run.jsonl')
    assert best is None and safer==(init,better) and promoted==[safer]
    assert {'margin_pending_saved','margin_pending_resume'}<={e for e,d in logs}


def test_margin_heartbeat_reports_progress_not_proof_and_never_stops_attempt():
    now=[0.]
    events=[]
    polls=[]
    identity=dict(family='floor',parent='trace',lap_ms=4772,sector=None,goal_gain_mm=1.5)
    progress=phases.MarginProgress(lambda e,d:events.append((e,d)),lambda:polls.append(now[0]),
                                   identity,clock=lambda:now[0])
    progress.stage='projection'
    progress.observe(22,0.001,.051)
    for t in (29.,30.,31.,59.,60.,3200.):
        now[0]=t
        progress.poll()
    assert polls==[29.,30.,31.,59.,60.,3200.]
    assert [d['seconds'] for e,d in events if e=='margin_attempt_progress']==[30.,60.,3200.]
    assert events[0]==('margin_attempt_start',dict(identity,stage='preparing'))
    assert events[-1][1]['projection_iteration']==22
    assert events[-1][1]['projection_extra_mm']==pytest.approx(1.)
    assert all(not e.startswith('verified') for e,_ in events)

def test_margin_heartbeat_checks_existing_deadline_before_reporting():
    def timeout():
        raise TimeoutError('outer search')
    events=[]
    progress=phases.MarginProgress(lambda e,d:events.append(e),timeout,{},clock=lambda:0.)
    progress.clock=lambda:90.
    with pytest.raises(TimeoutError,match='outer search'):
        progress.poll()
    assert events==['margin_attempt_start']


@pytest.mark.parametrize('slot,family,workers', [(0,'floor',[4,3]), (2,'regional',[3]),
                                                  (3,'regional-tail',[3])])
def test_dynamic_margin_lane_stays_active_when_speed_wins_then_archives_old_clock(monkeypatch,slot,family,workers):
    logs=[]; promoted=[]; previous=[]; received_workers=[]
    original=witness()
    base=proof()
    base['clearance_extra_mm']=np.linspace(0.9,18.,25)
    faster=witness((4,4,4,4,4,3))
    clock=[24]
    identity=phases.trace_identity(base)
    class FakeLane:
        active=False
        result=None
        def start(self,request,meta):
            assert request.workers==1
            assert meta['family']==family
            assert not request.condition_seed
            if family=='floor':
                assert np.isclose(request.clearance_goal,.0507)
                assert request.wall_guide_by_hold is None
            else:
                assert request.clearance_goal is None
                assert request.wall_guide_by_hold.shape==(6,)
                assert np.any(request.wall_guide_by_hold>.05)
            self.active=True
            self.metadata=meta
        def drain(self):
            if self.result is None:return [],None
            self.active=False
            result,self.result=self.result,None
            return [],SimpleNamespace(metadata=self.metadata,message=result)
    lane=FakeLane()
    portfolio=phases.ParallelFloor(lane,lambda e,d:logs.append((e,d)),4,100.)
    portfolio.next_family_slot=slot
    plant=SimpleNamespace(library='test')
    authority=SimpleNamespace(grid=SimpleNamespace(free=np.ones((3,3),bool),resolution=.05,
            origin=(0.,0.),yaw=0.),route=SimpleNamespace(gates=()))
    road=SimpleNamespace(footprint=None,gates=(),winding=-1)
    monkeypatch.setattr(phases,'rigid_margin_candidate',lambda *a,**k:None)
    def kernel(*args,workers):
        received_workers.append(workers)
        return SimpleNamespace(raw=None)
    monkeypatch.setattr(phases,'LiteralPrefixKernel',kernel)
    monkeypatch.setattr(phases.ca,'external',lambda *a:None)
    monkeypatch.setattr(phases,'condition',lambda q,*a:q)
    def transfer(q,*a,**k):
        return q,faster.ticks,dict(fingerprint='active' if lane.active else 'before')
    monkeypatch.setattr(phases,'wider_transfer',transfer)
    monkeypatch.setattr(phases,'alternative_transfer',transfer)
    monkeypatch.setattr(phases,'projection',lambda q,*a,**k:(q,dict(
        solver='target local residual' if lane.active else 'bounded local stall',
        last_defect=0. if lane.active else .1)))
    monkeypatch.setattr(phases,'_fixture',lambda q,N,*a:original if sum(N)==24 else faster)
    def prove(w,*a,**k):
        if w is faster:return faster,proof(23,1)
        if family=='regional-tail':
            assert k['workers']==4
            np.testing.assert_array_equal(k['wall_guide_by_hold'],phases.tail_margin_guide(original.ticks,base,2.8))
        p=proof(24,2);p['extra_mm']=1.
        return original,p
    monkeypatch.setattr(phases,'_prove',prove)
    def speed(w,p):
        clock[0]=23
        promoted.append(w)
    result,_=phases.search_floor(original,base,identity,None,1.,False,plant,authority,road,
        lambda:None,lambda:30.,lambda e,d:logs.append((e,d)),
        lambda *_:pytest.fail('old clock must not update current margin'),
        speed,4,floor_lane=portfolio,current_clock=lambda:clock[0],
        store_previous_margin=lambda w,p:previous.append(w))
    assert result[0] is faster and promoted==[faster]
    assert portfolio.busy and lane.active and received_workers==workers
    assert portfolio.next_family_slot==(phases._DYNAMIC_MARGIN.index(family)+1)%3+1
    assert not previous
    lane.result=dict(event='result',q=np.c_[original.knots[:-1],original.commands],
                     info=dict(solver='target local residual',last_defect=0.),seconds=37.)
    portfolio.collect()
    assert previous==[original] and not portfolio.busy
    assert any(e=='margin_retry' and d['outcome']=='proved previous clock' for e,d in logs)
