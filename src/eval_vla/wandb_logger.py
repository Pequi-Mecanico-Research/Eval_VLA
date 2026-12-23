"""Optional Weights & Biases logging, used when `SetupConfig.wandb` is True."""

from __future__ import annotations

import dataclasses
import numbers
from pathlib import Path

import numpy as np

from .config import SetupConfig


def start_run(config: SetupConfig, run_name: str):
    """The wandb run of this evaluation: created on the first call, shared by every metric family of the process.

    Raises:
        ValueError: If `config.wandb_project` is not set.
    """
    if not config.wandb_project:
        raise ValueError("SetupConfig(wandb=True) needs wandb_project")
    import wandb  # slow import, only paid with config.wandb

    if wandb.run is None:
        run = wandb.init(project=config.wandb_project, config=dataclasses.asdict(config), name=run_name)
        run.define_metric("episode")
        run.define_metric("*", step_metric="episode")  # families log the same episode in separate calls
    return wandb.run


def _scalars(row: dict) -> dict:
    """Columns as wandb values: lists of numbers (e.g. one per joint) become one value per position."""
    values = {}
    for key, value in row.items():
        if isinstance(value, (numbers.Number, str)):
            values[key] = value
        elif isinstance(value, (list, tuple)) and all(isinstance(v, numbers.Number) for v in value):
            values.update({f"{key}/{i}": v for i, v in enumerate(value)})
    return values


# boolean metrics of the operation family: flag column, per-joint peak column, threshold column, title, has gripper
_BOOLEAN_METRICS = {
    "collision": ("collision_detected", "collision_peaks", "collision_thresholds", "Collision", False),
    "jerks": ("jerks_detected", "jerks_peaks", "jerks_thresholds", "Jerk", True),
    "reset": ("reset_failed", "reset_joint_errors", "reset_tolerance", "Reset", True),
}


def _joint_names(count: int, gripper: bool) -> list[str]:
    return [f"joint_{i}" for i in range(count - gripper)] + ["gripper"] * gripper


# custom chart preset of a vertical bar (wandb.plot.bar is horizontal), one bar group per category and one bar per run
VERTICAL_BAR_PRESET = "eval-vla-vertical-bar"
_VERTICAL_BAR_SPEC = {
    "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
    "data": {"name": "wandb"},
    "title": "${string:title}",
    "mark": {"type": "bar", "tooltip": True},
    "encoding": {
        "x": {"field": "${field:label}", "type": "nominal", "axis": {"labelAngle": 0}},
        "xOffset": {"field": "name", "type": "nominal"},
        "y": {"field": "${field:value}", "type": "quantitative"},
        "color": {"field": "name", "type": "nominal", "title": "run"},
    },
}
_vertical_bar_id: str | None = None


def _vertical_bar_preset() -> str:
    """Id (`entity/name`) of the vertical bar preset, created in the entity of the run the first time it is needed."""
    global _vertical_bar_id
    if _vertical_bar_id is None:
        import wandb

        entity = wandb.run.entity
        try:
            _vertical_bar_id = wandb.Api().create_custom_chart(entity=entity, name=VERTICAL_BAR_PRESET, display_name="Eval VLA vertical bar",
                                                               spec_type="vega2", access="private", spec=_VERTICAL_BAR_SPEC)
        except Exception as exc:  # already created by an earlier run
            if "exist" not in str(exc).lower():
                print(f"Could not create the wandb chart preset {VERTICAL_BAR_PRESET!r}, using the existing one: {exc!r}")
            _vertical_bar_id = f"{entity}/{VERTICAL_BAR_PRESET}"
    return _vertical_bar_id


def vertical_bar(table, label: str, value: str, title: str):
    """Same as `wandb.plot.bar`, with vertical bars."""
    import wandb

    return wandb.plot_table(_vertical_bar_preset(), table, {"label": label, "value": value}, {"title": title})


def _share_chart(family: str, flags: list[bool], name: str, title: str) -> dict:
    """wandb version of `boolean_pie`: share of the episodes with each value, as vertical bars (wandb has no pie)."""
    import wandb

    if not flags:
        return {}
    share = wandb.Table(columns=["value", "episodes (%)"],
                        data=[["True", 100 * sum(flags) / len(flags)], ["False", 100 * (len(flags) - sum(flags)) / len(flags)]])
    return {f"{family}/{name}_share": vertical_bar(share, "value", "episodes (%)", f"{title} rate: {sum(flags)}/{len(flags)} episodes")}


def _flags(data: dict, column: str) -> list[bool]:
    return [bool(v) for v in data.get(column, []) if v is not None]


def csv_charts(family: str, csv_path: Path) -> dict:
    """The charts of the local graphs of `family` (see `plots.py`) that are not a value per episode, built from its CSV.

    The values per episode (completion time, latency, peaks per joint...) are logged as scalars by `log_episode`,
    so wandb draws them as its native line plots, one line per run. Each chart here is one wandb panel with a fixed
    key, so the same panel exists in every run and the runs can be compared in the project workspace.
    """
    import wandb
    from .plots import FAILURE_DESCRIPTIONS, _read_csv

    data = _read_csv(csv_path)
    if "episode" not in data:
        return {}
    charts: dict = {}

    if family == "statistical":
        charts |= _share_chart(family, _flags(data, "successes"), "success", "Success")
    elif family == "operation":
        for name, (flag, _, _, title, _) in _BOOLEAN_METRICS.items():
            charts |= _share_chart(family, _flags(data, flag), name, title)
        charts |= _share_chart(family, _flags(data, "human_interventions"), "human_intervention", "Human intervention")
        points = [[float(a), float(b) - float(a)] for intervals in data.get("human_intervention_intervals", []) for a, b in (intervals or [])]
        if points:
            table = wandb.Table(columns=["time in the episode (s)", "detection duration (s)"], data=points)
            charts[f"{family}/human_intervention_when"] = wandb.plot.scatter(
                table, "time in the episode (s)", "detection duration (s)", title="When the interventions happen")
    elif family == "failure_analysis" and "vlm_failure_type" in data:
        types = data["vlm_failure_type"]
        table = wandb.Table(columns=["failure type", "episodes"], data=[[c, types.count(c)] for c in FAILURE_DESCRIPTIONS])
        charts[f"{family}/failure_type"] = wandb.plot.bar(table, "failure type", "episodes", title="Failure type")
    return charts


def csv_summary(family: str, csv_path: Path) -> dict:
    """Run-level numbers from the CSV (rates and mean per joint). They go to the run summary, which is what the
    project table and its bar charts use to compare runs."""
    from .plots import _read_csv

    data = _read_csv(csv_path)
    summary: dict = {}
    flags = {"statistical": {"successes": "success_rate"},
             "operation": {flag: flag.replace("_detected", "_rate").replace("_failed", "_failure_rate") for flag, *_ in _BOOLEAN_METRICS.values()}
                          | {"human_interventions": "human_intervention_episode_rate"}}
    for column, key in flags.get(family, {}).items():
        values = [bool(v) for v in data.get(column, []) if v is not None]
        if values:
            summary[f"{family}/{key}"] = float(np.mean(values))
    if family == "operation":
        for flag, peaks, _, _, gripper in _BOOLEAN_METRICS.values():
            rows = [v for v in data.get(peaks, []) if v]
            if rows:
                means = np.mean(np.array(rows, dtype=float), axis=0)
                summary.update({f"{family}/{peaks}_mean/{n}": float(m) for n, m in zip(_joint_names(len(means), gripper), means)})
    return summary


def log_episode(run, family: str, row: dict, history: dict[str, list[float]], csv_path: Path | None = None) -> None:
    """Logs the episode `row` of a metric family, the charts built from its CSV, and run-level summaries.

    Scalars go to `<family>/<column>` (one line per run, so runs overlay in the line plots). The charts of the local
    graphs are rebuilt from `csv_path` and logged under `<family>/<chart>`. The summary holds the mean of each number
    over the episodes plus the rates and mean per joint, which is what the runs table of the project compares.
    """
    values = _scalars({k: v for k, v in row.items() if k != "episode"})
    data = {f"{family}/{key}": value for key, value in values.items()}
    if csv_path is not None:
        data |= csv_charts(family, csv_path)
    run.log({"episode": row["episode"], **data})

    for key, value in values.items():
        if isinstance(value, numbers.Number):
            history.setdefault(key, []).append(float(value))
            run.summary[f"{family}/{key}_mean"] = float(np.mean(history[key]))
    if csv_path is not None:
        for key, value in csv_summary(family, csv_path).items():
            run.summary[key] = value
