"""Research harness boundaries only: no Docker, compiler, solver or simulator."""
import json
from pathlib import Path
import stat
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

import command_ocp
import start_selection_ab as ab

ROOT = Path(ab.__file__).resolve().parents[1]
PRACTICE = ROOT/'f1tenth_planning/maps/practice.pgm'
BUNDLED = ROOT/'f1tenth_planning/trajectories/practice/witness.npz'
LIVE_SOURCE = 'f'*64
SYSTEM = Path('/run/docker.sock')
SYSTEM_ALIAS = Path('/var/run/docker.sock')
ROOTLESS = Path('/run/user/1042/docker.sock')


def mock_socket_discovery(monkeypatch, nodes, parents=None):
    """No local Unix socket is opened. Only explicit path metadata are mocked."""
    parents = {} if parents is None else parents
    original_lstat, original_resolve = Path.lstat, Path.resolve
    def lstat(path, *args, **kwargs):
        if path not in (SYSTEM, SYSTEM_ALIAS, ROOTLESS):
            return original_lstat(path, *args, **kwargs)
        item = nodes.get(path)
        if item is None:
            raise FileNotFoundError(path)
        if isinstance(item, Exception):
            raise item
        uid, inode, mode = item
        return SimpleNamespace(st_dev=4, st_ino=inode, st_uid=uid, st_mode=mode)
    def resolve(path, *args, **kwargs):
        if path in (SYSTEM.parent, SYSTEM_ALIAS.parent, ROOTLESS.parent):
            return parents.get(path, {SYSTEM_ALIAS.parent:SYSTEM.parent}.get(path,path))
        return original_resolve(path, *args, **kwargs)
    monkeypatch.setattr(ab.os,'getuid',lambda:1042)
    monkeypatch.setattr(Path,'lstat',lstat)
    monkeypatch.setattr(Path,'resolve',resolve)


@pytest.fixture
def input_paths(tmp_path):
    parent = tmp_path/'seed'; parent.mkdir()
    (parent/'witness.npz').write_bytes(BUNDLED.read_bytes())
    (parent/'report.json').write_text('must not be read: caller-controlled old report')
    (parent/'source_trace.npz').write_bytes(b'must not be read: foreign trace')
    return parent, tmp_path/'ab-output'


def test_quiet_guard_uses_only_fixed_local_socket_and_checked_commands(monkeypatch):
    mock_socket_discovery(monkeypatch,{SYSTEM:(0,1,stat.S_IFSOCK),SYSTEM_ALIAS:(0,1,stat.S_IFSOCK)})
    monkeypatch.setenv('DOCKER_HOST', 'tcp://irrelevant.example:2376')
    monkeypatch.setenv('DOCKER_CONTEXT', 'other-machine')
    seen=[]
    def run(argv, **kwargs):
        seen.append((argv, kwargs))
        return SimpleNamespace(stdout='init\nps\n' if argv[0].endswith('/ps') else '')
    monkeypatch.setattr(ab.subprocess,'run',run)
    ab.require_quiet()
    assert [cmd for cmd,_ in seen]==[['/usr/bin/ps','-eo','comm='],
        ['/usr/bin/docker','--host=unix:///run/docker.sock','ps','--quiet']]
    for _,kw in seen:
        assert kw['check'] is True and kw['timeout']==5
        assert not any(key.startswith('DOCKER') for key in kw['env'])


@pytest.mark.parametrize('which',['ps-error','opaque-list','daemon-error','daemon-timeout','missing-docker','busy','unity'])
def test_quiet_guard_fails_closed(monkeypatch,which):
    mock_socket_discovery(monkeypatch,{SYSTEM:(0,1,stat.S_IFSOCK)})
    def run(argv, **kwargs):
        is_ps=argv[0].endswith('/ps')
        if is_ps and which=='ps-error' or not is_ps and which=='daemon-error':
            raise subprocess.CalledProcessError(1,argv,output='')
        if not is_ps and which=='daemon-timeout': raise subprocess.TimeoutExpired(argv,5)
        if not is_ps and which=='missing-docker': raise FileNotFoundError(argv[0])
        if is_ps:
            return SimpleNamespace(stdout={'opaque-list':'','unity':'Unity.x86_64\n'}.get(which,'init\n'))
        if which=='unity': pytest.fail('must not query Docker after seeing a simulator')
        return SimpleNamespace(stdout='abc123' if which=='busy' else '')
    monkeypatch.setattr(ab.subprocess,'run',run)
    with pytest.raises(RuntimeError): ab.require_quiet()


def test_path_and_quiet_failures_do_not_mkdir_or_load_native(input_paths, tmp_path, monkeypatch):
    parent, out = input_paths
    calls=[]
    def no_native(*a,**k): pytest.fail('native code touched before path and quiet checks')
    monkeypatch.setattr(command_ocp,'production_command_map',no_native)
    def no_quiet():
        calls.append('quiet'); raise RuntimeError('busy now')
    monkeypatch.setattr(ab,'require_quiet',no_quiet)
    with pytest.raises(ValueError,match='outside the checkout'):
        ab.Context(ROOT,parent,PRACTICE,ROOT/'must-not-be-created')
    shortcut = tmp_path/'into-checkout'; shortcut.symlink_to(ROOT,target_is_directory=True)
    with pytest.raises(ValueError,match='outside the checkout'):
        ab.Context(ROOT,parent,PRACTICE,shortcut/'must-not-be-created')
    assert not calls and not (ROOT/'must-not-be-created').exists()
    with pytest.raises(RuntimeError,match='busy now'):
        ab.Context(ROOT,parent,PRACTICE,out)
    assert calls==['quiet'] and not out.exists()


def test_foreign_map_metadata_rejected_before_activity(tmp_path,input_paths,monkeypatch):
    parent,out=input_paths
    other=tmp_path/'practice.pgm'; other.write_bytes(PRACTICE.read_bytes())
    other.with_suffix('.yaml').write_bytes(PRACTICE.with_suffix('.yaml').read_bytes()+b'\n# different bytes\n')
    def no(*a,**kw): pytest.fail('must fail before quiet, native or output')
    monkeypatch.setattr(ab,'require_quiet',no)
    monkeypatch.setattr(command_ocp,'production_command_map',no)
    with pytest.raises(ValueError,match='matching YAML'):
        ab.Context(ROOT,parent,other,out)
    assert not out.exists()


def fixture_certificate(repo, candidate, map_path, folder, *, margin, rear_slip_limit, change=None):
    assert repo==ROOT and margin==.05 and rear_slip_limit is None
    assert map_path.name=='practice.pgm' and map_path.parent.name=='inputs'
    with np.load(candidate,allow_pickle=False) as archive:
        data=dict(archive)
    folder.mkdir()
    data['source_sha256']=LIVE_SOURCE
    state, command=data['state'],data['controls']
    count=command.shape[1]
    dense=np.repeat(state[:,0:1],25*count+1,axis=1)
    if change=='commands':
        dense_command=command.copy(); dense_command[0,0]+=1e-5
    else: dense_command=command
    if change=='initial': dense[0,0]+=1e-6
    if change=='copied': data['state']=state.copy(); data['state'][0,5]+=1e-6
    np.savez_compressed(folder/'witness.npz',**data)
    trace=folder/'source_trace.npz'
    np.savez_compressed(trace,state=dense,commands=dense_command,dt_s=.001,command_dt_s=.025)
    r=dict(status='source_witness_passed',original_witness_sha256=ab.sha(candidate),original_witness=str(candidate),
           trial_lap_s=count*.025,source_plant_sha256=LIVE_SOURCE,map_sha256=ab.sha(map_path),required_margin_m=.05,
           rear_slip_limit=None,unity_validated=False,mpc_validated=False,runtime_promoted=False,
           rollout=dict(recursive_start_only=True,reset_count=0,source_trace=str(trace),
               clearance_measurement=dict(source_tick_s=.001),minimum_1ms_footprint_slack_m=.004,
               full_lap_xy_max_m=.00001,source_tick_perimeter_validated=True))
    if change=='failure': r['status']='no_validated_witness'
    if change=='reset': r['rollout']['reset_count']=False
    if change=='tick': r['rollout']['clearance_measurement']['source_tick_s']=.005
    if change=='witness': r['original_witness_sha256']='a'*64
    if change=='digest': r['source_plant_sha256']='0'*64
    if change=='map': r['map_sha256']='0'*64
    if change=='margin': r['required_margin_m']=.03
    if change=='promotion': r['unity_validated']=True
    if change=='trace': r['rollout']['source_trace']=str(candidate.parent/'old.npz')
    if change=='slack': r['rollout']['minimum_1ms_footprint_slack_m']=-1e-9
    if change=='metadata': map_path.with_suffix('.yaml').write_text('was modified during replay')
    (folder/'report.json').write_text(json.dumps(r))
    return r


def substitute_certificate(monkeypatch,change=None):
    trace_sources, events = [], []
    monkeypatch.setattr(ab,'require_quiet',lambda:events.append('quiet'))
    def production(*a):
        assert events and events[-1]=='quiet'; events.append('model')
        return object(),LIVE_SOURCE
    monkeypatch.setattr(command_ocp,'production_command_map',production)
    def checked(*a,**kw):
        assert events and events[-1]=='quiet'; events.append('certify')
        return fixture_certificate(*a,**kw,change=change)
    monkeypatch.setattr(command_ocp,'certify_witness',checked)
    def source(trace,*a):
        trace_sources.append(trace)
        return SimpleNamespace(knots=lambda *arg:())
    monkeypatch.setattr(ab,'Source',source)
    monkeypatch.setattr(ab,'Spatial',lambda *a:object())
    monkeypatch.setattr(ab,'_parent_coordinates',lambda s:(None,np.linspace(0,1,s.shape[1]-1),
                                                                np.ones((s.shape[1]-1,2))))
    monkeypatch.setattr(ab,'choose_wall_spans',lambda *a:[])
    monkeypatch.setattr(ab,'diversify',lambda *a,**kw:[])
    return events,trace_sources


def test_parent_geometry_uses_only_the_fresh_exact_report_and_trace(monkeypatch,input_paths):
    parent,out=input_paths
    events, traces=substitute_certificate(monkeypatch)
    ctx=ab.Context(ROOT,parent,PRACTICE,out)
    assert ctx.hold_count==192 and ctx.digest==LIVE_SOURCE and ctx.floor==.004
    assert events==['quiet','quiet','model','quiet','certify']
    assert traces==[out/'baseline/source_trace.npz']
    record=json.loads((out/'parent-replay.json').read_text())
    assert record['source_only'] is True and record['source_sha256']==LIVE_SOURCE
    assert record['trace_sha256']==ab.sha(traces[0]) and record['inputs_sha256']['witness.npz']==ab.sha(BUNDLED)
    assert record['inputs_sha256']['practice.yaml']==ab.sha(PRACTICE.with_suffix('.yaml'))
    assert (out.stat().st_mode & 0o777)==0o700 and (out/'inputs').stat().st_mode & 0o77 == 0
    assert (parent/'source_trace.npz').read_bytes().startswith(b'must not be read')
    traces[0].write_bytes(b'changed later')
    with pytest.raises(ValueError, match='replay artifacts changed'):
        ctx.check_parent()


@pytest.mark.parametrize('change',['failure','reset','tick','witness','digest','map','margin','promotion','trace',
                                    'metadata','slack','commands','initial','copied'])
def test_inconsistent_fresh_evidence_is_never_used_for_geometry(change,monkeypatch,input_paths):
    parent,out=input_paths
    events, traces=substitute_certificate(monkeypatch,change)
    with pytest.raises(ValueError):
        ab.Context(ROOT,parent,PRACTICE,out)
    assert 'certify' in events and not traces and not (out/'parent-replay.json').exists()


def test_owned_rootless_only_is_local_and_no_system_daemon_is_assumed(monkeypatch):
    nodes={ROOTLESS:(1042,2,stat.S_IFSOCK)}
    mock_socket_discovery(monkeypatch,nodes)
    calls=[]
    def run(argv, **kwargs):
        if argv[0].endswith('/ps'): return SimpleNamespace(stdout='init\n')
        calls.append(argv[1])
        return SimpleNamespace(stdout='')
    monkeypatch.setattr(ab.subprocess,'run',run)
    ab.require_quiet()
    assert calls==[f'--host=unix://{ROOTLESS}']


@pytest.mark.parametrize('bad_side',[SYSTEM,ROOTLESS])
@pytest.mark.parametrize('problem',['busy','inaccessible','foreign','symlink','wrong_type','denied_metadata'])
def test_all_present_expected_local_daemons_must_confirm_quiet(monkeypatch,bad_side,problem):
    nodes={SYSTEM:(0,1,stat.S_IFSOCK),ROOTLESS:(1042,2,stat.S_IFSOCK)}
    owner=nodes[bad_side][0]
    if problem=='foreign': nodes[bad_side]=(999,2,stat.S_IFSOCK)
    if problem=='symlink': nodes[bad_side]=(owner,2,stat.S_IFLNK)
    if problem=='wrong_type': nodes[bad_side]=(owner,2,stat.S_IFREG)
    if problem=='denied_metadata': nodes[bad_side]=PermissionError(str(bad_side))
    mock_socket_discovery(monkeypatch,nodes)
    def run(argv, **kwargs):
        if argv[0].endswith('/ps'): return SimpleNamespace(stdout='init\n')
        if argv[1]==f'--host=unix://{bad_side}' and problem=='inaccessible':
            raise subprocess.CalledProcessError(1,argv,output='')
        if argv[1]==f'--host=unix://{bad_side}' and problem=='busy':
            return SimpleNamespace(stdout='running-id')
        return SimpleNamespace(stdout='')
    monkeypatch.setattr(ab.subprocess,'run',run)
    with pytest.raises(RuntimeError): ab.require_quiet()


@pytest.mark.parametrize('scenario',['none','foreign_parent','rebound'])
def test_no_implicit_or_rebound_daemon(monkeypatch,scenario):
    nodes={} if scenario=='none' else {ROOTLESS:(1042,2,stat.S_IFSOCK)}
    parents={ROOTLESS.parent:Path('/foreign')} if scenario=='foreign_parent' else {}
    mock_socket_discovery(monkeypatch,nodes,parents)
    def run(argv, **kwargs):
        if argv[0].endswith('/ps'): return SimpleNamespace(stdout='init\n')
        assert scenario=='rebound'
        nodes[ROOTLESS]=(1042,3,stat.S_IFSOCK)
        return SimpleNamespace(stdout='')
    monkeypatch.setattr(ab.subprocess,'run',run)
    with pytest.raises(RuntimeError): ab.require_quiet()


@pytest.mark.parametrize('after_model',[False,True])
def test_swapped_frozen_input_never_reaches_native_certificate(input_paths,monkeypatch,after_model):
    parent,out=input_paths
    count=[0]
    def guard():
        count[0]+=1
        if not after_model and count[0]==2:
            (out/'inputs/witness.npz').write_bytes(b'replacement before native model')
    def model(*a,**k):
        assert after_model, 'no pre-model load allowed for modified frozen bytes'
        (out/'inputs/witness.npz').write_bytes(b'replacement before native certificate')
        return object(),LIVE_SOURCE
    def no(*a,**kw): pytest.fail('must not certify a replacement to the frozen witness')
    monkeypatch.setattr(ab,'require_quiet',guard)
    monkeypatch.setattr(command_ocp,'production_command_map',model)
    monkeypatch.setattr(command_ocp,'certify_witness',no)
    with pytest.raises(ValueError,match='frozen parent witness changed'):
        ab.Context(ROOT,parent,PRACTICE,out)
    assert not (out/'parent-replay.json').exists()


@pytest.mark.parametrize('which',['source_trace.npz','witness.npz','report.json'])
def test_later_diversity_only_opens_exact_checked_replay_bytes(input_paths,monkeypatch,which):
    parent,out=input_paths
    _,_=substitute_certificate(monkeypatch)
    ctx=ab.Context(ROOT,parent,PRACTICE,out)
    dest=out/'independent-copy'
    record,states=ab.replay_checked(ctx,ctx.parent/'witness.npz',dest,ctx.hold_count)
    assert ab.validated_trace(ctx,record).tobytes()==states.tobytes()
    # Replace an existing trace with other numerically plausible content.
    path=dest/which
    if which.endswith('.npz'):
        with np.load(path,allow_pickle=False) as archive: changed=dict(archive)
        changed['state'][0,9]+=1e-6
        np.savez_compressed(path,**changed)
    else:
        path.write_text(path.read_text()+' ')
    with pytest.raises(ValueError,match='diversity replay artifacts changed'):
        ab.validated_trace(ctx,record)
