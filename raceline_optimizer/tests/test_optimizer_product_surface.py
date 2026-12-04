"""The supported launchers must not bring back the archived A/B CLI."""
import hashlib
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('launcher,map_help',[
    ('track_optimizer.py','PGM/image or ROS map YAML'),
    ('autonomous_search.py','--map'),
    ('command_ocp.py','--map'),
])
def test_normal_optimizer_cli_keeps_inputs_without_an_ab_experiment(tmp_path,launcher,map_help):
    help_result = subprocess.run([sys.executable,'-B',str(ROOT/launcher),'--help'],cwd=tmp_path,
                                 capture_output=True,text=True,timeout=20,check=True)
    assert map_help in help_result.stdout and '--output' in help_result.stdout
    assert '--arms' not in help_result.stdout and '--shorten --control --reach' not in help_result.stdout


def test_historical_files_are_not_advertised_as_an_optimizer_control():
    assert 'START_SELECTION_AB' not in (ROOT/'README.md').read_text()
    assert 'start_selection_ab' not in (ROOT/'README.md').read_text()


def test_exact_research_bytes_preserve_the_old_private_job_resume_pin(tmp_path, monkeypatch):
    import optimizer_input_campaign as app

    # Restore byte identity, not an exception to the existing code pin.
    restored = {'start_diversity.py':'a8d56c7996ff10a1fc48eb687b8fc3a577739fa43d2c9410a270d4eaa2a70e15',
                'start_selection_ab.py':'1f570aef380676aeb66ecf587f0dc5bea7badc8fc316ecc8feb3b45bd545e482'}
    for name,pin in restored.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==pin
    package_root=ROOT.parent
    pgm=package_root/'f1tenth_planning/maps/practice.pgm'
    upload=(pgm.read_bytes(),pgm.with_suffix('.yaml').read_bytes())
    # Virtual checkout closure for the exact mode transition; never delete from
    # the real checkout. The real manager builds and validates all manifests.
    source=tmp_path/'source'
    paths={p.relative_to(package_root) for p in ROOT.glob('*.py')}
    paths.update(map(Path,app.SOURCE_FILES))
    paths.update((Path('raceline_optimizer/command_ocp_kernel.cpp'),
                  Path('raceline_optimizer/clearance_policy.json')))
    for name in paths:
        dst=source/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        dst.write_bytes((package_root/name).read_bytes())
    monkeypatch.setattr(app,'HERE',source/'raceline_optimizer')
    monkeypatch.setattr(app,'REPO',source)
    pinned_code=app._files_digest()
    started=[]
    def record_spawn(manager,fd,token):
        started.append((manager.root,token))
    def no_native(*a,**kw):
        pytest.fail('must not launch a process in the compatibility regression')
    monkeypatch.setattr(app.InputCampaignManager,'_spawn',record_spawn)
    monkeypatch.setattr(app.subprocess,'Popen',no_native)

    old=app.InputCampaignManager(tmp_path/'old-private-job')
    ready=old.create(*upload,direction='clockwise')
    assert ready['phase']=='ready'
    original_manifest=(old.bundle/'manifest.json').read_bytes()
    assert app.read_json(old.bundle/'manifest.json')['code']==pinned_code
    old.action('start')
    assert len(started)==1 and old.status()['phase']=='paused'
    original_state=old.state.read_bytes()
    original_clock=(old.job/'clock.json').read_bytes()

    # Exact PR32 change to the globbed inputs: only these two were removed.
    for name in restored:
        (app.HERE/name).unlink()
    assert app._files_digest()!=pinned_code
    reopened=app.InputCampaignManager(old.root)
    with pytest.raises(ValueError,match='optimizer changed; prepare a new revision'):
        reopened.action('resume')
    assert len(started)==1 and reopened.state.read_bytes()==original_state
    assert (reopened.bundle/'manifest.json').read_bytes()==original_manifest
    assert (reopened.job/'clock.json').read_bytes()==original_clock

    for name in restored:
        (app.HERE/name).write_bytes((ROOT/name).read_bytes())
    assert app._files_digest()==pinned_code
    result=app.InputCampaignManager(old.root).action('resume')
    assert result['phase']=='running' and result['id']==ready['id']
    assert len(started)==2
    assert (reopened.bundle/'manifest.json').read_bytes()==original_manifest
    assert (reopened.job/'clock.json').read_bytes()==original_clock
    assert not list(reopened.work.iterdir()) and not (reopened.engine/'build_task').exists()
