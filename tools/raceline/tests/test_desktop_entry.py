"""Contract checks through the exact executable a preview user invokes."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT=Path(__file__).resolve().parents[3]
ENTRY=ROOT/'raceline-studio'
STATUS={'mode':'read-only-preview','actions':[],'catalog_open':False,'solver_available':False}


@pytest.fixture
def launch(tmp_path):
    home=tmp_path/'home with space'; home.mkdir()
    cwd=tmp_path/'unrelated cwd'; cwd.mkdir()
    alias=tmp_path/'Raceline Studio'; alias.symlink_to(ENTRY)
    env={**os.environ,'HOME':str(home),'XDG_DATA_HOME':str(home/'share'),'RACELINE_PYTHON':sys.executable}
    for key in ('DISPLAY','WAYLAND_DISPLAY','PYTHONPATH','PYTHONDONTWRITEBYTECODE'):
        env.pop(key,None)
    def run(*args, changes=None, executable=None):
        return subprocess.run([*(executable or [str(alias)]),*args],cwd=cwd,
                env={**env,**(changes or {})},capture_output=True,text=True,timeout=30)
    return run,home


def test_help_without_numerics_outside_checkout(launch,tmp_path):
    run,home=launch
    (tmp_path/'numpy.py').write_text("raise ImportError('NumPy was eagerly imported')")
    result=run('--help',changes={'PYTHONPATH':str(tmp_path)})
    assert result.returncode==0 and '--check' in result.stdout and '--status' in result.stdout
    assert '--install-launcher' not in result.stdout and '--state-dir' in result.stdout and '--preview' in result.stdout
    assert not list(home.iterdir())


def test_status_is_static_even_with_an_existing_state_dir(launch,tmp_path):
    run,home=launch
    secret=tmp_path/'untouched'; secret.mkdir()
    data=secret/'active.json'; data.write_text('broken production state')
    (home/'.sdu-apex-desktop-v3').symlink_to(secret,target_is_directory=True)
    (tmp_path/'numpy.py').write_text("raise ImportError('NumPy is unavailable')")
    result=run('--status',changes={'PYTHONPATH':str(tmp_path)})
    assert result.returncode==0 and json.loads(result.stdout)==STATUS
    assert data.read_text()=='broken production state'
    assert list(home.iterdir())==[home/'.sdu-apex-desktop-v3']


@pytest.mark.parametrize('args',[('--preview','--state-dir','not-created'),('--install-launcher',),('--start',),('--pause',),
                                 ('--resume',),('--prepare',),('--execute',),('--status','--state-dir','not-created'),
                                 ('--check','--status'),('--stat',)])
def test_bad_flags_cannot_open_or_create_any_state(launch,args):
    run,home=launch
    result=run(*args)
    assert result.returncode==2 and 'error:' in result.stderr and not list(home.iterdir())


def test_headless_window_failure_leaves_no_state(launch):
    run,home=launch
    result=run()
    assert result.returncode==1 and ('desktop session' in result.stderr or 'python3-tk' in result.stderr)
    assert 'Traceback' not in result.stderr and not list(home.iterdir())


def test_diagnostics_distinguish_missing_dependencies_and_tk(launch,tmp_path):
    run,home=launch
    (tmp_path/'numpy.py').write_text("raise ImportError('no numerical backend')")
    (tmp_path/'tkinter.py').write_text("raise ImportError('no Tk binding')")
    result=run('--check',changes={'PYTHONPATH':str(tmp_path)})
    assert result.returncode==1 and 'Preview imports: unavailable' in result.stderr
    assert 'Graphical session: unavailable' in result.stderr and 'python3-tk' in result.stderr
    assert 'Traceback' not in result.stderr and not list(home.iterdir())


def test_actual_headless_display_probe_is_not_reported_as_success(launch):
    run,home=launch
    result=run('--check')
    assert result.returncode==1 and 'Graphical session: unavailable' in result.stderr
    assert 'Preview imports: available (no solver loaded)' in result.stdout,result.stderr
    assert 'test window opened' not in result.stdout and not list(home.iterdir())


def test_invalid_python_selection_does_not_fall_back(launch,tmp_path):
    run,home=launch
    bad=run('--status',changes={'RACELINE_PYTHON':'relative executable'})
    assert bad.returncode==2 and 'absolute path' in bad.stderr
    bad=run('--status',changes={'RACELINE_PYTHON':str(tmp_path/'missing python')})
    assert bad.returncode==1 and 'not executable' in bad.stderr
    assert not list(home.iterdir())


def test_default_launcher_selects_repo_environment_then_path(launch,tmp_path):
    import shutil
    import shlex
    run,home=launch
    mirror=tmp_path/'relocated checkout'; mirror.mkdir()
    program=mirror/'raceline-studio'; shutil.copy2(ENTRY,program)
    (mirror/'tools').symlink_to(ROOT/'tools',target_is_directory=True)
    venv=mirror/'raceline_optimizer/.venv'; bindir=venv/'bin'; bindir.mkdir(parents=True)
    path_bin=tmp_path/'command path'; path_bin.mkdir()
    # Report the chosen executable to stderr, then still invoke the real preview.
    for expected in [bindir/'python',path_bin/'python3']:
        if expected.name=='python3':
            (bindir/'python').unlink(); bindir.rmdir(); venv.rmdir()
        expected.write_text('#!/bin/sh\nprintf "%s\\n" "$0" >&2\nexec '+shlex.quote(sys.executable)+' "$@"\n')
        expected.chmod(0o755)
        result=run('--status',changes={'RACELINE_PYTHON':'','PATH':str(path_bin)+os.pathsep+os.environ.get('PATH','')},
                   executable=[str(program)])
        assert result.returncode==0 and json.loads(result.stdout)==STATUS
        assert result.stderr.strip()==str(expected)
    assert not list(home.iterdir())


def test_preview_import_does_not_load_solver_and_precedes_tk(launch,tmp_path):
    run,home=launch
    (tmp_path/'numpy.py').write_text("raise ImportError('fixture map dependency missing')")
    (tmp_path/'tkinter.py').write_text("raise RuntimeError('fixture Tk marker')")
    changes={'PYTHONPATH':str(tmp_path)}
    normal=run(changes=changes)
    assert normal.returncode==1 and 'fixture map dependency missing' in normal.stderr
    assert 'fixture Tk marker' not in normal.stderr
    probe=run('--check',changes=changes)
    assert probe.returncode==1 and 'fixture Tk marker' in probe.stderr and not list(home.iterdir())
    (tmp_path/'numpy.py').unlink()
    for name in ('casadi','cv2','optimizer_input_campaign','optimizer_input_catalog','optimizer_solver'):
        (tmp_path/f'{name}.py').write_text("raise RuntimeError('solver packages not allowed')")
    probe=run('--check',changes=changes)
    assert 'Preview imports: available (no solver loaded)' in probe.stdout,probe.stderr
    assert 'solver packages not allowed' not in probe.stderr
    assert not list(home.iterdir())
