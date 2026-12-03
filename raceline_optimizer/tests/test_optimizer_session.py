"""Lifecycle, pinning and Linux ownership tests without running a solver."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

import optimizer_session as s


@pytest.fixture
def local(tmp_path, monkeypatch):
    # This fixture substitutes a private test repository; production derives
    # these paths from the installed checkout and has no test mode/admission.
    repo=tmp_path/'repo'
    code=repo/'raceline_optimizer'
    code.mkdir(parents=True)
    for name in s.CODE:
        (code/name).write_text(name)
    m=repo/s.MAP_REL
    m.parent.mkdir(parents=True)
    m.write_bytes(b'local unit fixture')
    m.with_suffix('.yaml').write_text('map metadata')
    monkeypatch.setattr(s,'REPO',repo)
    monkeypatch.setattr(s,'HERE',code)
    w=tmp_path/'witness.npz'
    w.write_bytes(b'unit lifecycle fixture, not a physical archive')
    r=tmp_path/'report.json'
    source='1'*64
    r.write_text(json.dumps(dict(status='source_witness_passed',source_plant_sha256=source,
        map_sha256=s.sha(m),required_margin_m=.05,rear_slip_limit=None,trial_lap_s=.025*192,
        rollout={'minimum_1ms_footprint_slack_m':.01})))
    b=tmp_path/'binding.json'
    b.write_text(json.dumps(dict(witness_sha256=s.sha(w),report_sha256=s.sha(r),map_sha256=s.sha(m),
        yaml_sha256=s.sha(m.with_suffix('.yaml')),source_plant_sha256=source,
        required_margin_m=.05,rear_slip_limit=None)))
    cfg=tmp_path/'trusted.json'
    cfg.write_text(json.dumps(dict(schema=s.SCHEMA,track='practice',engine=s.ENGINE,repo=str(repo),
        state_dir=str(tmp_path/'session'),witness=str(w),witness_sha256=s.sha(w),binding=str(b),
        binding_sha256=s.sha(b),minimum_packets=188,code_sha256={k:s.sha(code/k) for k in s.CODE})))
    return cfg,w,r


def test_idle_and_valid_action_names(local):
    obj=s.OptimizerSession(local[0])
    row=obj.status()
    assert row['state']=='idle' and row['campaign']['track']=='practice'
    assert row['capabilities']=={'start':True,'pause':False,'resume':False}
    assert row['global_optimum_proven'] is False
    assert obj.best_evidence() is None
    assert not obj.workspace.exists()
    with pytest.raises(ValueError):obj.action('run arbitrary script')
    with pytest.raises(s.SessionConflict):obj.action('pause')
    with pytest.raises(s.SessionConflict):obj.action('resume')


def test_simultaneous_start_no_duplicate_pause_latched_and_reload(local,monkeypatch):
    obj=s.OptimizerSession(local[0]); second=s.OptimizerSession(local[0])
    opened=[]
    def spawn(self,fd,token):
        opened.append(os.dup(fd))
    monkeypatch.setattr(s.OptimizerSession,'_spawn',spawn)
    barrier=threading.Barrier(8)
    def click(i):
        barrier.wait()
        return (obj if i%2 else second).action('start')
    try:
        with ThreadPoolExecutor(max_workers=8) as thread:
            views=list(thread.map(click,range(8)))
        assert len(opened)==1 and len({v['session_id'] for v in views})==1
        sid=views[0]['session_id']
        assert s.OptimizerSession(local[0]).status()['state']=='running'
        assert second.action('pause')['state']=='pausing'
        assert obj.action('pause')['state']=='pausing'
        with pytest.raises(s.SessionConflict):obj.action('resume')
        # Simulate the worker's genuine checkpoint transition while it owns
        # the same open-file description and deliberately still holds it.
        with obj._control():
            state=obj._load()
            obj._halt(state,'paused','paused_at_checkpoint')
        assert second.status()['state']=='paused'
        with pytest.raises(s.SessionConflict):obj.action('resume')
        os.close(opened.pop())
        assert obj.action('resume')['session_id']==sid
        assert obj.status()['state']=='running' and len(opened)==1
    finally:
        for fd in opened:os.close(fd)


def test_inherited_lock_survives_parent_close_and_stale_preserves_identity(local):
    obj=s.OptimizerSession(local[0])
    fd=obj._lock_owner(); assert fd is not None
    # Real exec with inherited OFD. The worker must be unambiguously detected
    # across another object and the original parent closing its description.
    ready_r,ready_w=os.pipe(); release_r,release_w=os.pipe()
    child=subprocess.Popen([sys.executable,'-c',
        'import os,sys; f,w,r=map(int,sys.argv[1:]); os.fstat(f); os.write(w,b"x"); os.read(r,1)',
        str(fd),str(ready_w),str(release_r)],pass_fds=(fd,ready_w,release_r))
    try:
        assert os.read(ready_r,1)==b'x'
        os.close(fd);fd=None
        with obj._control():
            state=obj._empty()
            state.update(state='running',reason='offline_search_running',token='d'*32,session_id='a'*32)
            obj._save(state)
        assert s.OptimizerSession(local[0]).status()['state']=='running'
        os.write(release_w,b'x')
        assert child.wait(timeout=10)==0
        after=s.OptimizerSession(local[0]).status()
        assert after['state']=='paused' and after['reason']=='interrupted_worker'
        assert after['session_id']=='a'*32 and after['capabilities']['resume']
    finally:
        if fd is not None:os.close(fd)
        for f in (ready_r,ready_w,release_r,release_w):os.close(f)
        child.wait(timeout=10)


def test_unknown_workspace_not_adopted_and_manifest_change_no_spawn(local,monkeypatch):
    obj=s.OptimizerSession(local[0])
    obj.workspace.mkdir()
    with pytest.raises(ValueError,match='unowned'):obj.status()
    obj.workspace.rmdir()
    obj.witness.write_bytes(b'changed')
    monkeypatch.setattr(s.OptimizerSession,'_spawn',lambda *a:pytest.fail('must fail before spawn'))
    with pytest.raises(ValueError,match='input changed'):obj.action('start')
    assert obj.status()['state']=='failed'
    assert obj.status()['reason']=='evidence_changed'
    assert not obj.state_file.exists()


def test_replay_claim_is_from_exact_local_gate_and_fails_closed(local):
    cfg,w,r=local
    obj=s.OptimizerSession(cfg)
    best=dict(path=str(w),sha256=s.sha(w),report=str(r),report_sha256=s.sha(r),count=192,slack=.01)
    obj._best_paths({'best':best})
    row=dict(status='yielded',head='f'*64,turns=1,best=best,source_only=True,runtime_promoted=False,
             global_optimum_proven=False,next_decision={'turn':{'kind':'shorter','count':191,'method':'dense'},
             'reason':'retry geometry'},stop_reason='yield-quota')
    st=obj._empty()
    for key,value in [('global_optimum_proven',True),('runtime_promoted',True),('source_only',False)]:
        with pytest.raises(ValueError):obj._accept_turn(st,dict(row,**{key:value}))
    obj._accept_turn(st,row)
    assert obj._snapshot(st)['campaign']['best_lap_s']==4.8
    assert obj._snapshot(st)['campaign']['next_decision']['method']=='dense'
    with pytest.raises(ValueError):obj._accept_turn(st,dict(row,head='2'*64),final=True)
    r.write_text('{}')
    assert obj._snapshot(st)['reason']=='evidence_changed'
    assert obj._snapshot(st)['campaign']['best_lap_s'] is None


def test_symlink_private_control_lock_is_rejected(local):
    obj=s.OptimizerSession(local[0])
    other=local[0].with_name('other')
    other.write_text('leave intact')
    obj.control_path.symlink_to(other)
    with pytest.raises(OSError):obj.status()
    assert other.read_text()=='leave intact'


def test_real_worker_boundary_protocol_with_controlled_engine_result(local,monkeypatch):
    from types import SimpleNamespace
    cfg,w,r=local
    obj=s.OptimizerSession(cfg)
    entered, finish = threading.Event(),threading.Event()
    spawned=[]; errors=[]; visits=[]
    best=dict(path=str(w),sha256=s.sha(w),report=str(r),report_sha256=s.sha(r),count=192,slack=.01)
    def controlled_engine(*,output,resume,on_turn,yield_requested,**kw):
        visits.append(resume)
        if not resume:
            output.mkdir()
            assert not yield_requested()
            entered.set()
            assert finish.wait(5)
            row=dict(status='yielded',head='b'*64,turns=1,best=best,source_only=True,
                     runtime_promoted=False,global_optimum_proven=False,
                     next_decision={'turn':{'kind':'shorter','count':191,'method':'dense'},'reason':'continue'},
                     last_decision={'turn':{'kind':'shorter','count':191},'diagnosis':{'label':'no-gain'},
                                    'accepted':False},stop_reason='yield-quota')
            on_turn(row)
            assert yield_requested()
            return row
        assert not yield_requested()
        row=dict(status='stopped',head='c'*64,turns=2,best=best,source_only=True,
                 runtime_promoted=False,global_optimum_proven=False,next_decision=None,
                 stop_reason='all-authorized-remaining-routes-spent')
        on_turn(row)
        return row
    monkeypatch.setitem(sys.modules,'spatial_chain',SimpleNamespace(run_chain=controlled_engine))
    def spawn(self,fd,token):
        owned=os.dup(fd)
        def worker():
            try:self.worker(owned,token)
            except Exception as exc:errors.append(exc)
        child=threading.Thread(target=worker,daemon=True)
        spawned.append(child)
        child.start()
    monkeypatch.setattr(s.OptimizerSession,'_spawn',spawn)
    first=obj.action('start')
    assert entered.wait(5)
    assert obj.action('pause')['state']=='pausing'
    # No signal, cancellation, or repeat start is issued during work.
    assert len(visits)==1
    finish.set()
    spawned[-1].join(5)
    assert not errors and not spawned[-1].is_alive()
    paused=obj.status()
    assert paused['state']=='paused' and paused['campaign']['turns']==1
    assert paused['campaign']['last_decision']['diagnosis']=='no-gain'
    assert obj.best_evidence()==(w,r)
    assert obj.action('resume')['session_id']==first['session_id']
    spawned[-1].join(5)
    assert not errors and not spawned[-1].is_alive()
    assert visits==[False,True]
    done=obj.status()
    assert done['state']=='exhausted' and done['campaign']['turns']==2
    assert not done['global_optimum_proven'] and not any(done['capabilities'].values())


def test_workspace_identity_refuses_replaced_private_directory(local,monkeypatch):
    obj=s.OptimizerSession(local[0])
    obj.workspace.mkdir()
    with obj._control():
        state=obj._empty()
        state.update(state='paused',reason='interrupted_worker',session_id='a'*32,
                     workspace_id=obj._workspace_id())
        obj._save(state)
    obj.workspace.rename(obj.private/'old-workspace')
    obj.workspace.mkdir()
    monkeypatch.setattr(s.OptimizerSession,'_spawn',lambda *a:pytest.fail('must not adopt replacement'))
    with pytest.raises(ValueError,match='unowned or replaced'):obj.action('resume')


def test_direct_worker_cannot_claim_unlocked_fd(local):
    obj=s.OptimizerSession(local[0])
    fd=s._open_private(obj.owner_path)
    try:
        with pytest.raises(ValueError,match='did not inherit'):obj.worker(fd,'a'*32)
    finally:
        os.close(fd)
