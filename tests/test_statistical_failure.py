import ast
import inspect
from pathlib import Path

import pytest

from eval_vla.config import SetupConfig
from eval_vla.foundation_models import vlm_failure
from eval_vla.metrics import failure_analysis as fa_module
from eval_vla.metrics.failure_analysis import FailureAnalysis
from eval_vla.metrics.statistical import Statistical

CONFIG = SetupConfig(
    robot_embodiment={}, camera_configuration={}, action_space={}, control_frequency=10.0,
    object_set={}, scene_layout={}, reset_procedure="manual", success_criteria="x",
    model_name="m", experiment_name="exp", task_name="Organize_the_table",
)


def test_latency_reports_p95_in_ms(tmp_path):
    stats = Statistical(CONFIG, run_dir=tmp_path)
    for ms in (10, 20, 30, 40, 100):
        result = stats.inference_latency(0.0, ms / 1000)
    assert result["inference_latency_unit"] == "ms"
    assert result["inference_latency_mean"] == pytest.approx(40.0)
    assert result["inference_latency_p95"] == pytest.approx(88.0)  # numpy linear interpolation


def test_latency_units_and_invalid_unit(tmp_path):
    stats = Statistical(CONFIG, run_dir=tmp_path)
    assert stats.inference_latency(0.0, 0.05, unit="sec")["inference_latency_mean"] == 0.05
    with pytest.raises(ValueError):
        stats.inference_latency(0.0, 0.05, unit="seconds")
    with pytest.raises(ValueError):
        stats.task_completion_time(0.0, 1.0, unit="seconds")


def test_latency_accumulates_without_steps_per_episode_and_restarts_each_episode(tmp_path):
    stats = Statistical(CONFIG, run_dir=tmp_path)
    stats.inference_latency(0.0, 0.010)
    second = stats.inference_latency(0.0, 0.090)
    assert second["inference_latency_mean"] == pytest.approx(50.0)  # was the last sample (90) with the default 0
    stats.end_episode()
    assert stats.inference_latency(0.0, 0.020)["inference_latency_mean"] == pytest.approx(20.0)


def test_latency_steps_per_episode_still_restarts(tmp_path):
    stats = Statistical(CONFIG, run_dir=tmp_path)
    stats.inference_latency(0.0, 0.010, steps_per_episode=2)
    stats.inference_latency(0.0, 0.030, steps_per_episode=2)
    assert stats.inference_latency(0.0, 0.050, steps_per_episode=2)["inference_latency_mean"] == pytest.approx(50.0)


def test_failure_analysis_defaults_to_ollama(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(fa_module, "classify_failure", lambda *a, **k: (calls.append(k) or ("grasping", "grasping")))
    analysis = FailureAnalysis(CONFIG, "video.mp4", run_dir=tmp_path)
    assert calls[0]["mode"] == "ollama"
    assert analysis.vlm_model == vlm_failure.DEFAULT_MODELS["ollama"]
    assert analysis.failure_type.value == "grasping"
    assert inspect.signature(vlm_failure.classify_failure).parameters["mode"].default == "ollama"


def test_example_calls_failure_analysis_with_config_first():
    tree = ast.parse((Path(__file__).parent.parent / "examples" / "eval.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "FailureAnalysis"]
    assert calls
    for call in calls:
        inspect.signature(FailureAnalysis.__init__).bind(None, *call.args, **{k.arg: None for k in call.keywords})
        assert isinstance(call.args[0], ast.Name) and call.args[0].id == "config"
