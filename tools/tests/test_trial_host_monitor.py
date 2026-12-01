import importlib.util
from pathlib import Path


SOURCE = Path(__file__).resolve().parents[1] / "sim" / "monitor_trial_host.py"
SPEC = importlib.util.spec_from_file_location("monitor_trial_host", SOURCE)
monitor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(monitor)


def test_linux_cpu_ranges_and_schedstat_counters(tmp_path):
    (tmp_path / "stat").write_text(
        "cpu 10 0 0 300 0 0 0 0\ncpu0 4 0 0 150 0 0 0 0\n"
        "cpu2 6 0 0 150 0 0 0 0\nctxt 32\n"
    )
    (tmp_path / "schedstat").write_text(
        "version 17\ncpu0 0 0 0 0 0 0 123 567 8\n"
        "domain0 SMT 000f 0 0\ncpu2 0 0 0 0 0 0 321 876 16\n"
    )
    (tmp_path / "pressure").mkdir()
    (tmp_path / "pressure/cpu").write_text("some avg10=0.01 avg60=0.00 total=96\n")
    assert monitor.cpu_list("0,2-4,2") == {0, 2, 3, 4}
    sample = monitor.snapshot({0}, tmp_path)
    assert sample["host_context_switches"] == 32
    assert sample["host_cpu_psi_some_us"] == 96
    assert sample["cores"] == {"0": {"cpu_ticks": [4, 0, 0, 150, 0, 0, 0, 0],
                                    "runtime_ns": 123, "runqueue_wait_ns": 567,
                                    "scheduled_tasks": 8}}
