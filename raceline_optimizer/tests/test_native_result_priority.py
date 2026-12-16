from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import optimizer_literal_cold as runner

def test_same_time_margin_reports_wider_verified_file():
    speed=dict(lap_s=4.774000000000001,extra_mm=.986622,witness='speed.npz')
    wide=dict(lap_s=4.774,extra_mm=2.128845,witness='wide.npz')
    assert runner.preferred_result(speed,wide) is wide
    assert runner.preferred_result(speed,None) is speed
    assert runner.preferred_result(None,None) is None
    assert runner.preferred_result(speed,dict(wide,lap_s=4.775)) is speed
    assert runner.preferred_result(speed,dict(wide,extra_mm=.5)) is speed
