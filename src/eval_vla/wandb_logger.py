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


def _boolean_charts(family: str, data: dict, flag_column: str, name: str, title: str) -> dict:
    """wandb version of `boolean_bar` + `boolean_pie`: True/False per episode, and the share of each value."""
    import wandb

    if flag_column not in data:
        return {}
    known = [(e, bool(v)) for e, v in zip(data["episode"], data[flag_column]) if v is not None]
    if not known:
        return {}
    flags = [f for _, f in known]
    per_episode = wandb.Table(columns=["episode", "value"], data=[[str(e), 1 if f else -1] for e, f in known])
    share = wandb.Table(columns=["value", "episodes (%)"],
                        data=[["True", 100 * sum(flags) / len(flags)], ["False", 100 * (len(flags) - sum(flags)) / len(flags)]])
    return {
        f"{family}/{name}_per_episode": wandb.plot.bar(per_episode, "episode", "value", title=f"{title} per episode (1 = True, -1 = False)"),
        f"{family}/{name}_share": wandb.plot.bar(share, "value", "episodes (%)", title=f"{title} rate: {sum(flags)}/{len(flags)} episodes"),
    }


def _joint_chart(family: str, data: dict, column: str, limit_column: str, name: str, title: str, gripper: bool) -> dict:
    """wandb version of `_joint_mean_errors`: mean per joint over the episodes against the threshold of each joint."""
    import wandb

    rows = [v for v in data.get(column, []) if v]
    if not rows:
        return {}
    means = np.mean(np.array(rows, dtype=float), axis=0)
    limits = [v for v in data.get(limit_column, []) if v is not None]
    names = _joint_names(len(means), gripper)
    # two series on the joint axis: the mean and its threshold (a scalar threshold is the same for every joint)
    ys, keys = [means.tolist()], ["mean"]
    if limits:
        ys.append(np.broadcast_to(np.asarray(limits[-1], dtype=float), means.shape).tolist())
        keys.append("threshold")
    return {f"{family}/{name}_mean_per_joint": wandb.plot.line_series(
        xs=list(range(len(means))), ys=ys, keys=keys, title=f"{title}: mean per joint (x: {', '.join(names)})", xname="joint")}


def _line_chart(family: str, data: dict, episodes: list, columns: dict, name: str, title: str) -> dict:
    import wandb

    series = {label: data[col] for label, col in columns.items() if col in data}
    if not series:
        return {}
    ys = [[np.nan if v is None else float(v) for v in values] for values in series.values()]
    return {f"{family}/{name}": wandb.plot.line_series(xs=list(episodes), ys=ys, keys=list(series), title=title, xname="episode")}


def csv_charts(family: str, csv_path: Path) -> dict:
    """The charts of the local graphs of `family` (see `plots.py`), as wandb charts built from its CSV.

    Each chart is one wandb panel with a fixed key, so the same panel exists in every run and the runs can be
    compared in the project workspace. A pie is shown as a bar of the True/False share, wandb has no pie chart.
    """
    from .plots import _read_csv

    data = _read_csv(csv_path)
    if "episode" not in data:
        return {}
    episodes = data["episode"]
    charts: dict = {}

    if family == "statistical":
        charts |= _boolean_charts(family, data, "successes", "success", "Success")
        charts |= _line_chart(family, data, episodes, {"completion time": "task_completion_list", "mean": "task_completion_mean"},
                              "task_completion_time", "Task completion time")
        charts |= _line_chart(family, data, episodes, {"episode mean": "inference_latency_mean"}, "inference_latency", "Inference latency")
    elif family == "operation":
        for name, (flag, peaks, limit, title, gripper) in _BOOLEAN_METRICS.items():
            charts |= _boolean_charts(family, data, flag, name, title)
            charts |= _joint_chart(family, data, peaks, limit, name, title, gripper)
        if "human_intervention_sec" in data:
            import wandb

            table = wandb.Table(columns=["episode", "seconds"], data=[
                [str(e), float(v)] for e, v in zip(episodes, data["human_intervention_sec"]) if v is not None])
            charts[f"{family}/human_intervention_time"] = wandb.plot.bar(table, "episode", "seconds", title="Human intervention time")
    elif family == "long_horizon":
        charts |= _line_chart(family, data, episodes, {"fraction of subtasks": "subtask_completion_rate"}, "subtask_completion_rate", "Subtask completion rate")
        charts |= _line_chart(family, data, episodes, {"subtasks": "average_completed_sequence_length"}, "average_completed_sequence_length",
                              "Average completed sequence length")
    elif family == "failure_analysis" and "vlm_failure_type" in data:
        import wandb
        from .plots import FAILURE_DESCRIPTIONS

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
             "operation": {flag: flag.replace("_detected", "_rate").replace("_failed", "_failure_rate") for flag, *_ in _BOOLEAN_METRICS.values()}}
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
