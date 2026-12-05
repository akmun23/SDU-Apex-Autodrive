"""Private map uploads, process lifetime, fail-closed evidence; never solve a cold lap here."""
import io
import os
from pathlib import Path
import time
import zipfile

import numpy as np
import pytest

import optimizer_input_campaign as app


@pytest.fixture
def maps():
    p=app.REPO/'f1tenth_planning/maps'
    return (p/'practice.pgm').read_bytes(),(p/'practice.yaml').read_bytes()


def actual_seed():
    return (app.REPO/'f1tenth_planning/trajectories/practice/witness.npz').read_bytes()


def test_fresh_inputs_durable_cold_and_seeded(tmp_path,maps):
    for name,seed in (('cold',None),('seeded',actual_seed())):
        m=app.InputCampaignManager(tmp_path/name)
        assert m.status()['phase']=='empty' and m.can_replace
        x=m.create(*maps,seed,direction='clockwise')
        assert (x['mode'],x['phase'],x['actions'],x['best_lap_s'])==(name,'ready',['start'],None)
        assert x==app.InputCampaignManager(tmp_path/name).status()
        assert m.can_replace and not list(m.workspace.iterdir())
        assert (m.bundle/'map.pgm').read_bytes()==maps[0]
        assert not any('trajectories' in str(p) or p.name=='build_task' for p in m.engine.rglob('*'))
        if seed:
            with np.load(m.bundle/'seed.npz',allow_pickle=False) as z, np.load(io.BytesIO(seed),allow_pickle=False) as orig:
                assert set(z.files)=={'schema','state','controls','dt_s'}
                assert np.array_equal(z['state'],orig['state']) and np.array_equal(z['controls'],orig['controls'])
            assert (m.bundle/'seed.npz').stat().st_mode & 0o777==0o400
        else:
            assert not (m.bundle/'seed.npz').exists()
        with pytest.raises(RuntimeError): m.create(*maps,direction='clockwise')


def test_failed_upload_does_not_consume_job(tmp_path,maps):
    m=app.InputCampaignManager(tmp_path/'job')
    pgm,y=maps
    iros=(app.REPO/'f1tenth_planning/maps/competition.pgm').read_bytes()
    for data,cfg in [(iros,y),(pgm[:250],y),
                     (pgm,y.replace(b'practice.pgm',b'../../x.pgm')),
                     (pgm,y+b'image: evil.pgm\n'),(pgm,y+b'extra: &x [*x]\n'),
                     (pgm,y.replace(b'0.05',b'.inf'))]:
        with pytest.raises(ValueError): m.create(data,cfg)
        assert m.status()['phase']=='empty' and not m.job.exists()
    assert m.create(pgm.replace(b'P5\n',b'P5\n# generated PGM\n',1),y,direction='clockwise')['phase']=='ready'


def test_npz_bounds_before_array_read(tmp_path,maps):
    m=app.InputCampaignManager(tmp_path/'job')
    seed=actual_seed()
    with np.load(io.BytesIO(seed),allow_pickle=False) as z:
        clean={k:z[k] for k in z.files}
    def encoded(values):
        stream=io.BytesIO()
        np.savez(stream,**values)
        return stream.getvalue()
    wrong=clean['controls'].copy()
    wrong[1,0]=1.01
    for data in (b'not an NPZ',encoded(dict(clean,controls=wrong)),encoded(dict(clean,dt_s=.01)),
                 encoded(dict(clean,state=clean['state']*np.nan)),encoded(dict(clean,controls=clean['controls'][:,1:])),
                 encoded(dict(clean,state=np.asarray([{'bad':1}],dtype=object))),
                 encoded(dict(clean,**{'../foreign':np.zeros(1)}))):
        with pytest.raises(ValueError): m.create(*maps,data)
        assert not m.job.exists()
    # Declare a huge shape in a tiny archive; missing payload must not allocate.
    archive=io.BytesIO()
    fake=io.BytesIO()
    np.lib.format.write_array_header_1_0(fake,dict(descr='<f8',fortran_order=False,shape=(21,2**31)))
    with zipfile.ZipFile(archive,'w') as z: z.writestr('state.npy',fake.getvalue())
    with pytest.raises(ValueError): m.create(*maps,archive.getvalue())
    assert m.status()['phase']=='empty'


def test_guards_private_roots_and_immutable_inputs(tmp_path,maps):
    private=tmp_path/'private'
    private.mkdir(mode=0o755)
    private.chmod(0o755)
    with pytest.raises(ValueError): app.InputCampaignManager(private)
    link=tmp_path/'link'
    link.symlink_to(private)
    with pytest.raises(ValueError): app.InputCampaignManager(link)
    with pytest.raises(ValueError): app.InputCampaignManager(app.REPO/'new_job')
    private.chmod(0o700)
    (private/'foreign').touch()
    with pytest.raises(ValueError): app.InputCampaignManager(private)
    m=app.InputCampaignManager(tmp_path/'valid')
    m.create(*maps,direction='clockwise')
    (m.bundle/'map.pgm').chmod(0o600)
    (m.bundle/'map.pgm').write_bytes(b'changed')
    assert m.status()['actions']==[]
    with pytest.raises(RuntimeError): m.action('start')


def test_pause_real_detached_worker_without_starting_search(tmp_path,maps):
    # Race-free: pause in the same control transition that spawns the actual
    # script. As soon as parent lock releases, the real child sees a pause.
    m=app.InputCampaignManager(tmp_path/'valid')
    m.create(*maps,direction='clockwise')
    original=m._spawn
    def pause_pending(fd,token):
        original(fd,token)
        state=m._load()
        state['phase']='pausing'
        app.write_json(m.state,state)
    m._spawn=pause_pending
    m.action('start')
    for _ in range(120):
        row=m.status()
        if row['phase']=='paused' and m.can_replace: break
        time.sleep(.05)
    assert row['phase']=='paused' and row['stage']=='paused_at_checkpoint', (m.job/'worker.log').read_text()
    assert row['actions']==['resume'] and not (m.engine/'build_task').exists()
    assert not list(m.workspace.iterdir())
    assert app.InputCampaignManager(tmp_path/'valid').status()['phase']=='paused'


def test_failed_evidence_while_owner_alive_cannot_replace(tmp_path,maps):
    m=app.InputCampaignManager(tmp_path/'active')
    m.create(*maps,direction='clockwise')
    fd=m._owner()
    try:
        # Even with an invalid engine checkpoint, held ownership is authoritative.
        (m.workspace/'optimizer.json').write_text('{}')
        assert m.status()['phase']=='failed'
        assert not m.can_replace
    finally:
        os.close(fd)


@pytest.mark.parametrize(
    'seeded,saved_policy,expected_policy',
    [(True,None,True),(False,None,False),(False,False,False),(False,True,True)],
    ids=['seeded','fresh-cold','resume-speed-first','resume-elite-first'],
)
def test_engine_only_takes_clean_normalized_inputs_no_unity(
        tmp_path,maps,monkeypatch,seeded,saved_policy,expected_policy):
    import track_optimizer
    import private_native_build
    job=tmp_path/'job'
    m=app.InputCampaignManager(job)
    m.create(*maps,actual_seed() if seeded else None,direction='clockwise')
    checkpoint=m.work/'optimizer.json'
    if saved_policy is not None:
        app.write_json(checkpoint,dict(schema='sdu-map-optimizer/v1',contract={'elite_first':saved_policy}))
        saved=checkpoint.read_bytes()
        m=app.InputCampaignManager(job)  # Reopen an existing same-revision job.
    captured={}
    monkeypatch.setattr(track_optimizer,'REPO',track_optimizer.REPO)
    monkeypatch.setattr(track_optimizer,'save_json_checkpoint',track_optimizer.save_json_checkpoint)
    monkeypatch.setattr(private_native_build,'prepare_private_native',lambda engine: {'status':'stock','reason':'test'})
    def inspect(**kw):
        captured.update(kw)
        return {'status':'plateau'}
    monkeypatch.setattr(track_optimizer,'run_track',inspect)
    m._run_engine(m._verify(m._load(),full=True),lambda:False)
    assert track_optimizer.REPO==m.engine
    assert captured['driving_reference'] is None
    assert captured['image']==m.bundle/'map.pgm'
    assert captured['metadata']==m.bundle/'map.yaml'
    assert captured['command_seed']==(m.bundle/'seed.npz' if seeded else None)
    assert captured.get('elite_first',True) is expected_policy
    if saved_policy is not None:
        assert checkpoint.read_bytes()==saved
    else:
        assert not checkpoint.exists()
    assert captured['output']==m.workspace and captured['margin']==.05
    assert captured['hybrid_time'] and 'runtime' not in captured
    assert captured['approved_route']==m.bundle/'selected_route.csv'
    c,d=m._route_contract(m._verify(m._load()))
    assert captured['route_sha256']==c['csv_sha256']
    assert captured['route_direction']==c['direction']=='clockwise'
    assert captured['route_gates']==c['gates']


def test_elapsed_and_reserve_require_independent_proof(tmp_path,maps):
    m=app.InputCampaignManager(tmp_path/'tested')
    m.create(*maps,direction='clockwise')
    manifest=m._verify(m._load())
    export=m.work/'exports'/'isolated'
    export.mkdir(parents=True)
    wp=export/'witness.npz'
    wp.write_bytes(actual_seed())
    rp=export/'report.json'
    src='a'*64
    route,route_sha=m._route_contract(manifest)
    trace=m.work/'starts'/'seed'/'source_trace.npz'
    trace.parent.mkdir(parents=True)
    trace.write_bytes(b'unit serializer stand-in for the independently replayed archive')
    report=dict(status='source_witness_passed',source_plant_sha256=src,required_margin_m=.05,
        map_sha256=app.PRACTICE_PGM,trial_lap_s=4.8,rollout={'minimum_1ms_footprint_slack_m':.01,
        'source_trace':str(trace)},map_route_validation=dict(schema='sdu-native-map-route-proof/v1',
        status='passed',direction='clockwise',route_sha256=route_sha,crossing_ticks=[{}, {}, {}, {}],
        trace_sha256=app._sha(trace.read_bytes())))
    app.write_json(rp,report)
    mp=export/'manifest.json'
    app.write_json(mp,dict(lap_s=4.8,witness_sha256=app._sha(wp.read_bytes()),source_plant_sha256=src,
        unity_validated=False,mpc_validated=False,runtime_promoted=False,source_only=True,
        direction='clockwise',map_route_sha256=route_sha,
        files={'witness':str(wp),'validation':str(rp)}))
    protected=dict(schema='sdu-map-optimizer/v1',source_only=True,global_minimum_proven=False,runtime_promoted=False,
        contract=dict(image_sha256=app.PRACTICE_PGM,metadata_sha256=manifest['files']['map.yaml'],source_sha256=src,
                      direction='clockwise',expected_winding=-1,required_margin_m=.05,map_route=route,
                      map_route_sha256=route_sha,route_implementation_sha256=app._sha(
                          (app.HERE/'optimizer_route_contract.py').read_bytes())),
        best_lap_s=4.8,best_manifest=str(mp))
    app.write_json(m.work/'optimizer.json',protected)
    app.write_json(m.job/'clock.json',dict(id=manifest['id'],start_wall_ns=time.time_ns()-2_000_000_000,
                                           milestones_wall_s={}))
    m._measure(manifest)
    row=m.status()
    assert row['best_lap_s']==4.8 and row['best_reserve_m']==.01
    assert row['milestones_wall_s']['first_valid']>=2 and len(row['milestones_wall_s'])==4
    first=row['milestones_wall_s']
    m._measure(manifest)
    assert m.status()['milestones_wall_s']==first
    app.write_json(rp,dict(report,map_sha256='0'*64))
    assert m.status()['phase']=='failed' and m.status()['best_lap_s'] is None


def test_recover_ready_clock_after_first_start_crash(tmp_path,maps,monkeypatch):
    m=app.InputCampaignManager(tmp_path/'recover')
    ready=m.create(*maps,direction='clockwise')
    old=dict(id=ready['id'],start_wall_ns=time.time_ns()-1_000_000_000,milestones_wall_s={})
    app.write_json(m.job/'clock.json',old)
    def launch_fails(fd,token): raise OSError('injected launch failure')
    monkeypatch.setattr(m,'_spawn',launch_fails)
    assert m.action('start')['phase']=='failed'  # reached Popen instead of clock collision
    assert app.read_json(m.job/'clock.json')==old


def test_exact_one_hold_threshold_not_rounded_percentage(tmp_path,maps,monkeypatch):
    m=app.InputCampaignManager(tmp_path/'hold')
    ready=m.create(*maps,direction='clockwise')
    app.write_json(m.job/'clock.json',dict(id=ready['id'],start_wall_ns=time.time_ns(),milestones_wall_s={}))
    monkeypatch.setattr(m,'_progress',lambda manifest:(None,193*.025,.001))
    m._measure(m._verify(m._load()))
    marks=app.read_json(m.job/'clock.json')['milestones_wall_s']
    assert {'first_valid','within_1pct','within_one_hold'}==set(marks)
