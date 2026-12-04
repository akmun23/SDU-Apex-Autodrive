"""Offline-only validation against real repo artifacts and synthetic report data."""
from pathlib import Path
import json
import shutil
import sys
import types

import pytest

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE))
from optimizer_trial_preview import (DEFAULT_CONFIG,PRACTICE_CSV,PRACTICE_SHA, PreviewError,
                                     practice_reference,preview_cases,read_config,read_trial)


def synthetic_summary_files(tmp_path):
    """Pinned schema-shaped synthetic fixture; not a recording or real run."""
    manifest=tmp_path/'run_manifest.json'
    report=tmp_path/'report.json'
    manifest.write_text(json.dumps({
        'schema':'sdu-apex-mpc-run-manifest/v1','sealed_before_launch':True,'run_id':'synthetic-fixture',
        'runtime':{'track':'practice','trajectory':{'sha256':PRACTICE_SHA},'diagnostics':'on'},
        'trajectory_sha256':PRACTICE_SHA,
    }))
    report.write_text(json.dumps({
        'schema':'sdu_apex_mpc_run_report/v4','experiment_regime':'live_closed_loop',
        'metadata':{'trajectory_sha256':PRACTICE_SHA,'operator_supplied_run_metadata':{}},
        'summary':{'recorded_lap_times_s':[5.0,4.85,4.85],'lap_time_event_source':'lap_counter_transition',
                   'cycles_scored':150,'published_commands':149,
                   'gate_ms':{'count':140,'p95':18.5,'max':22.25,'at_or_over_budget':1},
                   'score_cutoff_reason':None},
    }))
    return report,manifest


def test_practice_lock_and_read_only_numeric_config(tmp_path):
    assert practice_reference(ROOT)==PRACTICE_SHA
    other=tmp_path/PRACTICE_CSV; other.parent.mkdir(parents=True)
    shutil.copyfile(ROOT/'f1tenth_planning/trajectories/competition/raceline.csv',other)
    with pytest.raises(PreviewError,match='has changed'): practice_reference(tmp_path)
    config=tmp_path/'local parameters.yaml'
    shutil.copyfile(ROOT/DEFAULT_CONFIG,config)
    before=config.read_bytes(); base,sha=read_config(config)
    assert base['weight_e_y']==4500 and base['weight_e_psi']==1450 and len(sha)==64
    names,rows=preview_cases(base,[('weight_e_y','4500,4000,4000'),('weight_e_psi','1450,1500')])
    assert names==('weight_e_y','weight_e_psi')
    assert rows==((4500,1450),(4500,1500),(4000,1450),(4000,1500))
    assert preview_cases(base,[('weight_e_y','')])==((),((),))
    assert config.read_bytes()==before


@pytest.mark.parametrize('bad',[('weight_e_y','NaN'),('weight_e_y','inf'),('weight_e_y','-1'),
                               ('weight_e_y','1e-999'),('weight_e_y','1e-100'),('weight_e_y','1e308'),('weight_e_y','1e8'),('weight_e_y','1,,2'),
                               ('max_speed_mps','4'),('sqp_iterations','100')])
def test_bad_axes_are_not_applied(bad):
    base,_=read_config(ROOT/DEFAULT_CONFIG)
    with pytest.raises(PreviewError): preview_cases(base,[bad])


def test_combination_and_duplicate_limits():
    base,_=read_config(ROOT/DEFAULT_CONFIG)
    with pytest.raises(PreviewError,match='16 cases'):
        preview_cases(base,[('weight_e_y','1,2,3,4,5'),('weight_e_psi','1,2,3,4,5')])
    with pytest.raises(PreviewError,match='distinct'):
        preview_cases(base,[('weight_e_y','1'),('weight_e_y','2')])


def test_preview_deduplicates_effective_node_weights_across_baseline_and_axes(tmp_path):
    p=tmp_path/'base.yaml'
    p.write_text((ROOT/DEFAULT_CONFIG).read_text().replace('4500.0','4500.0000000001'))
    base,_=read_config(p)
    assert base['weight_e_y']==4500.0
    assert preview_cases(base,[('weight_e_y','4500.0000000001,4500.0001,4500.0004,4500.0005'),
                               ('weight_e_psi','1450,1450.000000001')])==(
                                   ('weight_e_y','weight_e_psi'),
                                   ((4500.0,1450.0),(4500.00048828125,1450.0)))
    # Before float32 deduplication there are nominally 25 combinations, but only one effective case.
    assert preview_cases(base,[('weight_e_y','4500,4500.00001,4500.00002,4500.00003,4500.00004'),
                               ('weight_e_psi','1450,1450.00001,1450.00002,1450.00003,1450.00004')])[1]==(
                                   (4500.0,1450.0),)
    # A finite, nonzero representable float32 subnormal is distinct from a rounded zero.
    assert preview_cases(base,[('weight_e_y','1e-45,1.1e-45')])[1][1][0]==2**-149


@pytest.mark.parametrize(('old','new'), [
    ('weight_e_y: 4500.0','weight_e_y: &anchor 4500.0'),
    ('weight_e_y: 4500.0','weight_e_y: true'),
    ('weight_e_y: 4500.0','weight_e_y: 4500'),
    ('weight_e_y: 4500.0','weight_e_y: 1.0e-100'),
    ('weight_e_y: 4500.0','weight_e_y: "4500.0"'),
    ('weight_e_y: 4500.0','weight_e_y: 4500.0\n    weight_e_y: 4000'),
    ('/**:','/other_controller:'),
])
def test_config_rejects_typed_or_structurally_ambiguous_values(tmp_path,old,new):
    p=tmp_path/'bad.yaml';p.write_text((ROOT/DEFAULT_CONFIG).read_text().replace(old,new))
    with pytest.raises(PreviewError): read_config(p)


def test_import_mpc_export_values_as_reported_not_verified(tmp_path):
    report,manifest=synthetic_summary_files(tmp_path)
    actual=read_trial(report,manifest)
    assert actual.lap_times_s==(5.,4.85,4.85) and actual.run_id=='synthetic-fixture'
    assert (actual.gate_p95_ms,actual.gate_max_ms,actual.gate_misses)==(18.5,22.25,1)
    data=json.loads(report.read_bytes());data['summary']['gate_ms']=None
    report.write_text(json.dumps(data))
    assert read_trial(report,manifest).gate_p95_ms is None


@pytest.mark.parametrize('failure',['other_track','different_run','other_hash','claimed_other_track','claimed_other_hash','nested_other_hash','nested_bad','nested_no_hash','stale_laps','bad_counts','reordered_p95','dupe'])
def test_report_fail_closed(tmp_path,failure):
    report,manifest=synthetic_summary_files(tmp_path)
    r=json.loads(report.read_bytes()); m=json.loads(manifest.read_bytes())
    if failure=='other_track': m['runtime']['track']='competition'
    if failure=='different_run': r['metadata']['operator_supplied_run_metadata']['run_id']='another'
    if failure=='other_hash': r['metadata']['trajectory_sha256']='a'*64
    if failure=='claimed_other_track':
        r['metadata']['operator_supplied_run_metadata']['runtime']={'track':'competition'}
    if failure=='claimed_other_hash':
        r['metadata']['operator_supplied_run_metadata']['trajectory_sha256']='a'*64
    if failure in ('nested_other_hash','nested_bad','nested_no_hash'):
        asserted=r['metadata']['operator_supplied_run_metadata']
        asserted['run_id']=m['run_id']; asserted['trajectory_sha256']=PRACTICE_SHA
        asserted['runtime']={'track':'practice','trajectory':
            {'sha256':'a'*64} if failure=='nested_other_hash' else [] if failure=='nested_bad' else {}}
    if failure=='stale_laps': r['summary']['lap_time_event_source']='unavailable'
    if failure=='bad_counts': r['summary']['published_commands']=155
    if failure=='reordered_p95': r['summary']['gate_ms']['max']=3.
    manifest.write_text(json.dumps(m));report.write_text(json.dumps(r))
    if failure=='dupe': report.write_text('{"schema":"bad","schema":"good"}')
    with pytest.raises(PreviewError):read_trial(report,manifest)


def test_real_report_exporter_model_consumes_synthetic_events(tmp_path,monkeypatch):
    # Load the repository's actual pure report aggregation. Stand-in modules
    # fail if a ROS decoder is touched; the fixture contains only decoded events.
    def forbidden(*args,**kwargs): pytest.fail('must not invoke ROS or subprocesses')
    for name,attrs in (
        ('rclpy.serialization',('deserialize_message',)),
        ('rosbag2_py',('ConverterOptions','SequentialReader','StorageFilter','StorageOptions')),
        ('rosidl_runtime_py.utilities',('get_message',))):
        module=types.ModuleType(name)
        for key in attrs:setattr(module,key,forbidden)
        monkeypatch.setitem(sys.modules,name,module)
    import importlib.util
    from tools import analysis
    # Import the actual pipeline in a separate package so stubs never leak into
    # later tests of the normal ROS-installed tools.analysis package.
    namespace=types.ModuleType('offline_exporter_contract')
    namespace.__path__=analysis.__path__
    monkeypatch.setitem(sys.modules, namespace.__name__, namespace)
    for name in ('evaluate_mpc_bag','export_mpc_run_report'):
        qualname=f'{namespace.__name__}.{name}'
        spec=importlib.util.spec_from_file_location(qualname,ROOT/'tools/analysis'/f'{name}.py')
        module=importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules,qualname,module)
        setattr(namespace,name,module)
        spec.loader.exec_module(module)
    writer=namespace.export_mpc_run_report
    e=writer.evaluator
    report,manifest=synthetic_summary_files(tmp_path)
    metadata={'trajectory_sha256':PRACTICE_SHA,
              'operator_supplied_run_metadata':json.loads(manifest.read_bytes())}
    monkeypatch.setattr(writer,'build_metadata',lambda *_:metadata)
    data={
        e.LAP:[{'bag_time':0.,'value':0},{'bag_time':5.,'value':1},{'bag_time':9.85,'value':2}],
        e.LAST_LAP:[{'bag_time':5.001,'value':5.0},{'bag_time':9.851,'value':4.85}],
        e.DIAGNOSTICS:[{'bag_time':1.,'json':{'status':'accepted_feasible','command_published':True,
                                               'publication_gate_elapsed_ms':18.5}}],
    }
    exported,_=writer.make_report(ROOT,tmp_path,data,None,None,5.,'live_closed_loop')
    report.write_text(json.dumps(exported,allow_nan=False))
    result=read_trial(report,manifest)
    assert result.lap_times_s==(5.0,4.85)
    assert result.gate_p95_ms==18.5 and result.gate_max_ms==18.5 and result.cycles==1
    metadata['operator_supplied_run_metadata']['runtime']['trajectory']['sha256']='a'*64
    conflicting,_=writer.make_report(ROOT,tmp_path,data,None,None,5.,'live_closed_loop')
    report.write_text(json.dumps(conflicting,allow_nan=False))
    with pytest.raises(PreviewError,match='Attached runtime trajectory hash'): read_trial(report,manifest)
