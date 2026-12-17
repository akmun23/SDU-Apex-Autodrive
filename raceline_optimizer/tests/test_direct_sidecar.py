"""Exercise the normal CLI run loop with cheap injected lane/native proof."""
from contextlib import nullcontext
import json
from types import SimpleNamespace
import numpy as np
import pytest
import optimizer_literal_cold as runner
import optimizer_portfolio_lane as lane_module
from optimizer_pending_candidate import direct_draft_spec,load_draft


@pytest.mark.parametrize('mode',['foreground wins','foreground deadline','both deadline','natural stall','terminal lag','proof refusal','forged','missing','serial','margin busy','chain wins','chain loses','child stall','child timeout','child reserve','proof runtime','repair reserve','repair error','repair not attempted','inherited release'])
def test_direct_sidecar_keeps_foreground_and_promotes_only_checked_best(tmp_path,monkeypatch,mode):
    arr=np.zeros((21,21));arr[:,3]=.8;arr[-1,2]=-2*np.pi
    ticks=(245,)*19+(235,)
    witness=runner.make_fixture(ticks,[[0.,.03]]*20,arr,winding=-1,map_sha256='a'*64,
                               route_sha256='b'*64,model_sha256='c'*64)
    grid=SimpleNamespace(resolution=.05,origin=(0.,0.),yaw=0.,free=np.zeros((3,3),bool))
    authority=SimpleNamespace(grid=grid,map_digest='a'*64,route=SimpleNamespace(winding=-1,sha256='b'*64,gates=()))
    scope=SimpleNamespace(projects=0,proofs=[],kernels=[],launches=[],advance=[],parent_xy=[])
    ambiguous=mode in ('proof runtime','repair reserve','repair error','repair not attempted')
    chain=mode in ('chain wins','chain loses','child stall','child timeout','child reserve') or ambiguous
    inherited=mode=='inherited release'
    expected_targets=([4850,4809] if inherited else [4850,4848,4849,4847] if mode=='child stall' else
                      [4850,4848] if mode in ('child timeout','child reserve') or ambiguous else
                      [4850,4848,4846] if chain else [4850])
    def proof(w,*args,**kwargs):
        scope.proofs.append(sum(w.ticks))
        if mode=='proof refusal' and sum(w.ticks)==4810:
            raise ValueError('literal 50 mm proof required')
        if mode=='proof runtime' and sum(w.ticks)==4848:
            raise RuntimeError('simulated proof transport error')
        return dict(lap_s=sum(w.ticks)*.001,extra_mm=.9,trace=np.full((2,21),sum(w.ticks)),clearance_profile={})
    def advance(q,N,goal,lim):
        scope.advance.append((N,goal))
        scope.parent_xy.append((goal,q[1,0]))
        if inherited and sum(N)==4809 and goal==4807:return None
        if not chain and sum(N)==4850 and goal==4848:return None
        return q,(*N[:-1],goal-sum(N[:-1]))
    class Lane:
        def __init__(self):self.active=False;self.request=None;self.drains=0
        def start(self,request,identity):
            assert not self.active and request.direct and request.condition_seed
            assert request.wall_guide_by_hold is None and request.clearance_goal is None
            assert request.workers==1
            i=len(scope.launches)
            assert sum(request.ticks)==expected_targets[i]
            assert identity['chain_depth']==(0 if inherited else [0,1,1,2][i] if mode=='child stall' else i)
            assert identity['fallback']==(mode=='child stall' and i==2)
            expected_parent=([4890,4810][i] if inherited else [4890,4850,4850,4849][i] if mode=='child stall' else
                             [4890,4850,4848][i])
            assert identity['parent']==runner.trace_identity(dict(trace=np.full((2,21),expected_parent)))
            scope.launches.append(request)
            self.request,self.identity=request,identity
            self.active=True
        def drain(self):
            if not self.active or mode=='both deadline' or sum(self.request.ticks) in (4846,4847):return [],None
            if inherited and scope.projects==1:return [],None
            self.drains+=1
            if mode=='terminal lag' and self.drains<3:return [],None
            self.active=False
            accepted=self.request.q.copy()
            if chain:accepted[1,0]=sum(self.request.ticks)*1.e-5
            if mode=='child timeout' and sum(self.request.ticks)==4848:
                return [],lane_module.LaneTerminal(self.identity,dict(event='timeout',draft=accepted,error='budget'))
            result=dict(event='result',q=accepted,info=dict(last_defect=0.,solver='target local residual'))
            if sum(self.request.ticks)==4848:
                if mode=='child reserve':result['info']=dict(last_defect=1.,solver='proof reserve')
                if mode=='child stall':result['info']=dict(last_defect=1.,solver='bounded local stall')
                if ambiguous and mode!='proof runtime':
                    result['info']=dict(last_defect=4.*runner.TOL,solver='bounded local stall')
            if mode!='missing':
                result['ticks']=self.request.ticks if mode!='forged' else (*self.request.ticks[1:],self.request.ticks[0])
            return [],lane_module.LaneTerminal(self.identity,result)
        def close(self):
            if (mode=='both deadline' or chain) and self.active:
                self.active=False
                q=self.request.q.copy();q[1,0]=.456
                return [],lane_module.LaneTerminal(self.identity,dict(event='timeout',draft=q,error='budget'))
            return self.drain()
    initial_cut=lambda clock,seconds:80 if clock==4890 else 40
    def project(q,k,*args,remember,observe=None,**options):
        scope.projects+=1
        remember(q)
        if inherited and scope.projects==2:
            assert scope.kernels==[3,3] and scope.proofs==[4890,4810]
            observe(127,99.*runner.TOL,.051)
            assert scope.proofs==[4890,4810,4850]
            assert len(scope.launches)==1
            observe(128,99.*runner.TOL,.051)
            assert len(scope.launches)==2
            observe(129,99.*runner.TOL,.051)
            assert scope.proofs==[4890,4810,4850,4809]
            raise TimeoutError()
        if scope.projects>1:raise TimeoutError()
        if mode in ('serial','margin busy'):assert observe is None
        else:
            observe(127,99.*runner.TOL,.051)
            assert not scope.launches
            observe(128,12.*runner.TOL,.051)
            assert not scope.launches
            observe(129,99.*runner.TOL,.051)
            assert len(scope.launches)==1 and scope.kernels[0]+scope.launches[0].workers==4
            observe(130,98.*runner.TOL,.051)
            assert scope.proofs==([4890] if inherited or mode in ('both deadline','terminal lag','forged','missing') else [4890,4850])
            if chain:
                observe(131,97.*runner.TOL,.051)
                assert any(goal==4848 and x==pytest.approx(.04850) for goal,x in scope.parent_xy)
                if mode=='child stall':
                    observe(132,96.*runner.TOL,.051)
                    assert scope.proofs==[4890,4850,4849]
                    assert any(goal==4849 and x==pytest.approx(.04850) for goal,x in scope.parent_xy)
                    assert any(goal==4847 and x==pytest.approx(.04849) for goal,x in scope.parent_xy)
                elif mode in ('child timeout','child reserve') or ambiguous and mode!='proof runtime':
                    assert scope.proofs==[4890,4850]
                else:assert scope.proofs==[4890,4850,4848]
                assert [sum(req.ticks) for req in scope.launches]==expected_targets
        q=q.copy();q[1,0]=.123;remember(q)
        if mode in ('foreground deadline','both deadline','forged','missing','chain wins','child stall','child timeout','child reserve') or ambiguous:raise TimeoutError()
        if mode in ('natural stall','terminal lag'):
            return q,dict(last_defect=1.,solver='bounded local stall',iterations=130)
        return q,dict(last_defect=0.,solver='target local residual',iterations=130)
    monkeypatch.setattr(lane_module,'PortfolioLane',Lane)
    if mode=='margin busy':
        class BusyMargin(runner.ParallelFloor):
            busy=property(lambda self:True)
            foreground_workers=property(lambda self:self.workers-1)
        monkeypatch.setattr(runner,'ParallelFloor',BusyMargin)
    monkeypatch.setattr(runner,'prepare_authority',lambda *a,**k:authority)
    monkeypatch.setattr(runner,'NativeOrbit',lambda *a,**k:SimpleNamespace(digest='c'*64,library='none',prove=proof))
    monkeypatch.setattr(runner.tire_seed,'limits',lambda *a:None)
    monkeypatch.setattr(runner,'geos_footprint_session',lambda *a,**k:nullcontext(None))
    monkeypatch.setattr(runner,'resume_first_cut',initial_cut)
    monkeypatch.setattr(runner,'advance',advance)
    monkeypatch.setattr(runner,'condition',lambda q,*a:q)
    def kernel(lib,N,*,workers):
        scope.kernels.append(workers)
        return SimpleNamespace(raw=None)
    monkeypatch.setattr(runner,'LiteralPrefixKernel',kernel)
    monkeypatch.setattr(runner,'projection',project)
    if mode=='repair not attempted':
        monkeypatch.setattr(runner,'joint_repair_eligible',lambda *a:False)
    if mode in ('repair reserve','repair error'):
        def repair(*args,**kwargs):
            if mode=='repair error':raise RuntimeError('simulated helper error')
            return None  # The helper did not say why it returned.
        monkeypatch.setattr(runner,'rescue_joint_seam',repair)
    source=tmp_path/'parent.npz';runner.save_durable_witness(source,witness)
    out=tmp_path/'run'
    assert runner.run(tmp_path,tmp_path/'map',tmp_path/'yaml',out,'clockwise',None,360.,source,
                      workers=1 if mode=='serial' else 4)==0
    rows=[json.loads(line) for line in (out/'run.jsonl').read_text().splitlines()]
    best=rows[-1]['best']
    if inherited:
        assert best['lap_s']==pytest.approx(4.809)
        assert [row['target_ms'] for row in rows if row['event']=='direct_sidecar_start']==[4850,4809]
        assert [row['lap_s'] for row in rows if row['event']=='direct_sidecar_promoted']==[4.809]
    elif chain:
        side_proofs=[row for row in rows if row['event']=='verified_direct_sidecar']
        timed=mode in ('child timeout','child reserve') or ambiguous
        expected=[4.850] if timed else [4.850,4.849] if mode=='child stall' else [4.850,4.848]
        assert [row['lap_s'] for row in side_proofs]==pytest.approx(expected)
        if len(side_proofs)>1:assert side_proofs[1]['parent']==side_proofs[0]['trace_sha']
        assert best['lap_s']==pytest.approx(4.810 if mode=='chain loses' else expected[-1])
        final_target=expected_targets[-1]
        expected_drafts=[(final_target,side_proofs[-1]['trace_sha'],.04848 if timed else .456)]
        if mode=='child stall':expected_drafts.append((4848,side_proofs[0]['trace_sha'],.04848))
        for target,identity,qx in expected_drafts:
            pending=next(r for r in rows if r['event']=='direct_pending_saved' and r['target_ms']==target)
            assert pending['parent']==identity
            ident,_=direct_draft_spec('c'*64,'a'*64,'b'*64,identity,(*ticks[:-1],target-4655))
            kept,schedule=load_draft(out/'pending'/pending['file'],ident)
            assert sum(schedule)==target and kept[1,0]==pytest.approx(qx)
        fallback=[r for r in rows if r['event']=='direct_sidecar_fallback']
        assert [r['next_target_ms'] for r in fallback]==([4849] if mode=='child stall' else [])
        if fallback:assert fallback[0]['parent']==side_proofs[0]['trace_sha']
        assert sum(r['event']=='direct_sidecar_promoted' for r in rows)==(0 if mode=='chain loses' else 1)
    elif mode=='foreground deadline':
        assert best['lap_s']==pytest.approx(4.850) and rows[-1]['stop']=='search budget'
        assert any(row['event']=='direct_sidecar_promoted' for row in rows)
        issued=next(row for row in rows if row['event']=='direct_pending_saved' and row['target_ms']==4810)
        identity,_=direct_draft_spec('c'*64,'a'*64,'b'*64,issued['parent'],(*ticks[:-1],155))
        restored,schedule=load_draft(out/'pending'/issued['file'],identity)
        assert sum(schedule)==4810 and restored[1,0]==pytest.approx(.123)
    elif mode in ('natural stall','terminal lag','proof refusal'):
        assert best['lap_s']==pytest.approx(4.850)
        saved=next(i for i,row in enumerate(rows) if row['event']=='direct_pending_saved' and row['target_ms']==4810)
        promoted=next(i for i,row in enumerate(rows) if row['event']=='direct_sidecar_promoted')
        proved=next(i for i,row in enumerate(rows) if row['event']=='verified_direct_sidecar')
        assert saved<promoted
        if mode=='terminal lag':
            assert saved<proved
            assert all(goal!=4848 for _,goal in scope.advance)
        issued=rows[saved]
        baseline=next(row['baseline']['trace_sha'] for row in rows if row['event']=='resume')
        assert issued['parent']==baseline and issued['parent']!=best['trace_sha']
        ident,_=direct_draft_spec('c'*64,'a'*64,'b'*64,baseline,(*ticks[:-1],155))
        restored,schedule=load_draft(out/'pending'/issued['file'],ident)
        assert sum(schedule)==4810 and restored[1,0]==pytest.approx(.123)
        assert scope.advance[-1]==((*ticks[:-1],195),4810)
    elif mode=='both deadline':
        assert best['lap_s']==pytest.approx(4.890)
        saved={row['target_ms']:row for row in rows if row['event']=='direct_pending_saved'}
        assert saved.keys()=={4810,4850}
        for target,last in ((4810,.123),(4850,.456)):
            issued=saved[target]
            ident,_=direct_draft_spec('c'*64,'a'*64,'b'*64,issued['parent'],(*ticks[:-1],target-4655))
            restored,schedule=load_draft(out/'pending'/issued['file'],ident)
            assert sum(schedule)==target and restored[1,0]==pytest.approx(last)
    elif mode in ('missing','forged'):
        assert best['lap_s']==4.890
        assert any(row['event']=='direct_sidecar_refused' for row in rows)
        assert not any(row['event']=='verified_direct_sidecar' for row in rows)
    else:
        assert best['lap_s']==pytest.approx(4.810)
        assert scope.advance[-1][0]==(*ticks[:-1],155)
        if mode=='margin busy':assert not scope.launches and scope.kernels[0]==3
        if mode=='foreground wins':assert any(row['event']=='verified_direct_sidecar' for row in rows)
        assert not any(row['event']=='direct_sidecar_promoted' for row in rows)
