"""The supported launchers must not bring back the archived A/B CLI."""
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


def test_archived_start_selection_is_not_an_active_product_command(tmp_path):
    path = ROOT/'start_selection_ab.py'
    result = subprocess.run([sys.executable,'-I','-S','-B',str(path),'--help'],cwd=tmp_path,
                            capture_output=True,text=True,timeout=5)
    assert not path.exists()
    assert result.returncode != 0 and not result.stdout
    assert not any(tmp_path.iterdir())
