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
    def timeout(*args):raise TimeoutError()
    monkeypatch.setattr(phases,'alternative_transfer',timeout)
    best,_=phases.search_floor(ref,proof(),phases.trace_identity(proof()),None,1.,False,
        SimpleNamespace(library='test'),None,SimpleNamespace(footprint=None,gates=None),lambda:None,lambda:next(left),
        lambda e,d:logs.append((e,d)),lambda *a:None,lambda *a:None,1)
    assert best is None
    assert logs[-1][1]['reason']=='search budget exhausted during portfolio'


def test_resume_only_remembers_completed_probes_for_same_verified_seed(tmp_path):
    import json
    p=tmp_path/'run.jsonl'
    p.write_text('\n'.join(json.dumps(x) for x in [
        dict(event='speed_retry',parent='same',target_ms=23,outcome='resolved',fingerprint='a'*64),
        dict(event='speed_retry',parent='same',target_ms=23,outcome='censored',fingerprint='b'*64),
        dict(event='speed_retry',parent='other',target_ms=23,outcome='resolved',fingerprint='c'*64),
        dict(event='margin_retry',parent='same',lap_ms=24,outcome='resolved',family='regional',sector=2,goal_gain_mm=.5),
        dict(event='margin_retry',parent='same',lap_ms=24,outcome='proved',family='regional',sector=3,goal_gain_mm=.5),
        dict(event='speed_retry',parent='same',target_ms=23,outcome='proved',fingerprint='d'*64),
        dict(event='margin_retry',parent='same',lap_ms=24,outcome='censored',family='regional',sector=1,goal_gain_mm=.5),
        dict(event='margin_retry',parent='same',lap_ms=24,outcome='resolved',family='regional-tail',sector=None,goal_gain_mm=2.8),
    ])+'\nmalformed\n')
    assert phases.restored_attempts(p,'same',24)==({'a'*64},{('same','regional',2,.5),('same','regional-tail',None,2.8)})


def test_multi_hold_transfer_changes_two_distinct_sectors_without_duplicate():
    from optimizer_alternative_timing import alternative_transfer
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
