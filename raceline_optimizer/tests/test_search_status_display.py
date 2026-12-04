"""Exercise the actual private worker, track and campaign with mocked native edges."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

import command_campaign as numerical
import optimizer_input_campaign as app
import private_native_build
import track_optimizer as driver
from optimizer_route_contract import load_map_route
from search_status_observation import legacy_display, summarize_legacy_track
from test_optimizer_input_campaign import actual_seed, maps


def test_private_worker_reports_limit_without_claiming_exhaustion(tmp_path,maps,monkeypatch):
    manager=app.InputCampaignManager(tmp_path/'actual-status-worker')
    manager.create(*maps,actual_seed(),direction='clockwise')
    m=manager._verify(manager._load())
    route=load_map_route(manager.bundle/'selected_route.csv',m['files']['selected_route.csv'],
                         m['direction'],m['route_gates'])
    monkeypatch.setattr(driver,'REPO',driver.REPO)
    monkeypatch.setattr(driver,'save_json_checkpoint',driver.save_json_checkpoint)
    monkeypatch.setattr(private_native_build,'prepare_private_native',
                        lambda repo: {'status':'test-no-native'})
    source='a'*64
    monkeypatch.setattr(driver,'production_command_map',lambda *a: (None,source))
    def mocked_native_certificate(repo,seed,image,folder,**caps):
        folder.mkdir(parents=True)
        witness=folder/'witness.npz'
        shutil.copyfile(seed,witness)
        count=numerical.source_count(witness)
        trace=folder/'source_trace.npz'
        # Test fixture only. Keeps real independent route-trace validation
        # active, without invoking native dynamics or any plant constructor.
        xy=np.vstack([route.xy,route.xy[:1]])
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        turns=np.linspace(0.,1.,count*25+1)
        at=(turns+.1379)%1.*arc[-1]
        state=np.zeros((21,len(at)))
        state[0]=np.interp(at,arc,xy[:,0])
        state[1]=np.interp(at,arc,xy[:,1])
        state[2]=turns*2*np.pi*route.winding
        np.savez(trace,state=state,dt_s=.001,command_dt_s=.025)
        csv=folder/'raceline.csv'
        csv.write_text('fixture source-model export\n')
        report=dict(status='source_witness_passed',source_plant_sha256=source,
                    map_sha256=app._sha(Path(image).read_bytes()),trial_lap_s=count*.025,
                    required_margin_m=.05,rollout=dict(source_trace=str(trace),
                                                    minimum_1ms_footprint_slack_m=.004),
                    reference_export={'csv':str(csv)})
        app.write_json(folder/'report.json',report)
        return report
    monkeypatch.setattr(driver,'certify_witness',mocked_native_certificate)
    calls=[]
    def stopped(**kw):
        calls.append(kw)
        p=kw['output']
        p.mkdir(parents=True)
        count=kw['count']
        with np.load(kw['command_seed'],allow_pickle=False) as dat:
            driver.save_command_checkpoint(p/'witness.npz',dat['state'][:,:count+1],
                dat['controls'][:,:count],source,.1,1)
        report=dict(status='no_validated_witness',ipopt_status='Maximum_CpuTime_Exceeded',
                    termination_reason='Maximum_CpuTime_Exceeded',
                    max_constraint_violation=.1,
                    rollout=dict(full_lap_xy_max_m=.1,violating_source_ticks=[]))
        app.write_json(p/'report.json',report)
        return report
    def bounded_actual_campaign(**kw):
        # Same real dispatcher/checkout. Narrow the test domain to one packet
        # difference; keep both direct starts and the physical route checker.
        count=numerical.source_count(kw['seed'])
        kw.update(solve=stopped,digest=source,hybrid_time=False,elite_refinements=0,phases=1,
                  target_seconds=(count-1)*.025)
        return numerical.run_campaign(**kw)
    monkeypatch.setattr(driver,'run_campaign',bounded_actual_campaign)
    owner=manager._owner()
    assert owner is not None
    token='b'*32
    with manager._control():
        state=manager._load()
        state.update(phase='running',stage='starting',token=token)
        app.write_json(manager.state,state)
        app.write_json(manager.job/'clock.json',
                       dict(id=state['id'],start_wall_ns=time.time_ns(),milestones_wall_s={}))
    manager.worker(owner,token)
    assert len(calls)==2
    measured=app.InputCampaignManager(manager.root).status()
    assert measured['phase']=='finished' and measured['stage']=='plateau'
    assert measured['actions']==[]
    assert measured['search_outcome']==dict(code='budget_limit_reported',reasons=['cpu_limit'])
    assert measured['best_lap_s']>0 and measured['best_reserve_m']==.004
    engine=manager.work/'optimizer.json'
    data=app.read_json(engine)
    removed=data.pop('search_observation')
    app.write_json(engine,data)
    legacy=manager.status()
    assert legacy['search_outcome']==dict(code='outcome_unverified',reasons=[])
    assert legacy['best_lap_s']==measured['best_lap_s'] and legacy['actions']==[]
    # A status artifact cannot invent a verified conclusion or add actions.
    removed['producer_reasons']=['verified_plateau','cpu_limit']
    app.write_json(engine,dict(data,search_observation=removed))
    invalid=manager.status()
    assert invalid['search_outcome']==legacy['search_outcome'] and invalid['actions']==[]
    assert invalid['best_lap_s']==measured['best_lap_s']


@pytest.mark.parametrize('bad',[{'independent_goal_conclusion':True},
    {'limited_counts':{'cpu_limit':True}}, {'limited_counts':{'cpu_limit':9}},
    {'predictor_stop':['cpu_limit']}, {'disposition':'unverified'}, {'scope':'foreign'}])
def test_malformed_producer_telemetry_cannot_promote_a_limited_claim(bad):
    report=dict(schema='sdu-legacy-search-stop-observation/v1',incumbent_sha256='a'*64,
                scope='local-command-starts-and-parent-predictor',attempted_count=2,
                limited_counts={'cpu_limit':1},predictor_stop=None,disposition='limited',
                independent_goal_conclusion=False)
    summary=summarize_legacy_track('plateau',[report,dict(report,**bad)])
    assert summary['invalid_observation'] is True
    assert legacy_display('finished','plateau',summary)==dict(code='outcome_unverified',reasons=[])


def test_lifecycle_and_ambiguous_prior_effect():
    assert legacy_display('paused','interrupted',None)==dict(code='interrupted_unknown',reasons=[])
    assert legacy_display('running','starting',None) is None
    assert legacy_display('finished','search_domain_reached',None)==dict(code='configured_boundary',reasons=[])
    assert legacy_display('finished','plateau',None)==dict(code='outcome_unverified',reasons=[])
    summary=summarize_legacy_track('plateau',[dict(
        schema='sdu-legacy-search-stop-observation/v1',incumbent_sha256='a'*64,
        scope='local-command-starts-and-parent-predictor',attempted_count=2,
        limited_counts={'cpu_limit':1,'ambiguous_stop':1},predictor_stop=None,disposition='limited',
        independent_goal_conclusion=False)])
    assert legacy_display('finished','plateau',summary)==dict(code='outcome_unverified',reasons=[])


def test_catalog_package_import_and_direct_worker_cli_need_no_pythonpath(tmp_path):
    root=Path(app.__file__).resolve().parents[1]
    command=(
        'import sys; '
        'from pathlib import Path; '
        'assert all(not str(p).endswith("/raceline_optimizer") for p in sys.path); '
        'from raceline_optimizer.optimizer_input_catalog import InputCampaignCatalog; '
        'from raceline_optimizer.optimizer_input_campaign import InputCampaignManager; '
        'from unittest.mock import patch; '
        'marker=object(); '
        'probe=patch.object(InputCampaignManager, "preview", return_value=marker); '
        'preview=probe.start(); '
        'assert InputCampaignCatalog.preview(b"pgm-probe", b"yaml-probe") is marker; '
        'preview.assert_called_once_with(b"pgm-probe", b"yaml-probe"); '
        'probe.stop(); '
        'assert InputCampaignCatalog(Path(sys.argv[1])).status()["phase"] == "empty"'
    )
    env=dict(os.environ)
    env.pop('PYTHONPATH',None)
    env['PYTHONDONTWRITEBYTECODE']='1'
    packaged=subprocess.run([sys.executable,'-E','-s','-B','-c',command,str(tmp_path/'catalog')],
                            cwd=root,env=env,capture_output=True,text=True,check=False)
    assert packaged.returncode==0, packaged.stderr
    # The detached worker runs this same file by absolute path in its private
    # directory, with no external import prefix. A missing --worker is an
    # intentional early exit proving the CLI import route without a native run.
    cli=subprocess.run([sys.executable,'-E','-s','-B',str(root/'raceline_optimizer/optimizer_input_campaign.py')],
                       cwd=tmp_path,env=env,capture_output=True,text=True,check=False)
    assert cli.returncode==1 and 'Internal worker only' in cli.stderr
