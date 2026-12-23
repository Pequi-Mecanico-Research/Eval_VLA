"""Graphs of the episode CSVs written by `EvalVLA.end_episode` (one PNG per metric family).

    plot_statistical(csv_path, out_dir)       -> statistical.png
    plot_operation(csv_path, out_dir)         -> operation.png
    plot_failure_analysis(csv_path, out_dir)  -> failure_analysis.png
    plot_long_horizon(csv_path, out_dir)      -> long_horizon.png

Panels whose columns are missing from the CSV (e.g. metrics not implemented yet) show "no data yet".
"""

from __future__ import annotations

import ast
import csv
import textwrap
import warnings
from pathlib import Path

import matplotlib
import matplotlib.style
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from .foundation_models.vlm_failure import FAILURE_DESCRIPTIONS

STYLE_NAME = "Solarize_Light2"

# colors with a meaning, taken from the Solarized palette of the style
COLORS = {"blue": "#268BD2", "orange": "#CB4B16", "green": "#859900", "red": "#DC322F",
          "sky": "#2AA198", "purple": "#6C71C4", "grey": "#657B83", "light_yellow": "#E3BC3F",
          "bright_orange": "#F28C1E", "azure": "#1E84F2",  # azure is the complement of bright_orange on the color wheel
          "aqua": "#1FBF9F", "crimson": "#BF1F3F",         # crimson is the complement of aqua
          "blue_black": "#0B1522", "dark_brown": "#5A2E0C",  # dark_brown is the complement of blue_black
          "olive": "#C4BF6C",                                  # olive is the complement of purple
          "magenta": "#D33682"}                                # long_horizon, used by no other metric

# (True / error color, False / ok color) of each boolean metric: the second is the complement of the first
METRIC_COLORS = {"collision": (COLORS["blue_black"], COLORS["dark_brown"]),
                 "jerks": (COLORS["aqua"], COLORS["crimson"]),
                 "reset": (COLORS["bright_orange"], COLORS["azure"]),
                 "human_intervention": (COLORS["purple"], COLORS["olive"])}

SAVE_SETTINGS = {"savefig.dpi": 150, "savefig.bbox": "tight"}


def _style():
    """Same look as `plt.style.use(STYLE_NAME)`, only while drawing, so the caller's matplotlib is not changed."""
    return matplotlib.style.context([STYLE_NAME, SAVE_SETTINGS])


def _parse(value: str):
    """CSV cell -> number, bool, list, None or the original string."""
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value or None


def _read_csv(path: str | Path) -> dict[str, list]:
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    return {key: [_parse(row[key]) for row in rows] for key in (rows[0] if rows else {})}


def _floats(values: list) -> np.ndarray:
    return np.array([np.nan if v is None else float(v) for v in values])


def _has(data: dict, *columns: str) -> bool:
    return all(column in data for column in columns)


def _empty(ax, title: str, message: str = "no data yet") -> None:
    ax.set_title(title)
    ax.text(0.5, 0.5, message, ha="center", va="center", color=COLORS["grey"], transform=ax.transAxes)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])


def _episodes(ax) -> None:
    ax.set_xlabel("episode")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def _save(fig: Figure, out_dir: str | Path, name: str) -> Path:
    path = Path(out_dir) / f"{name}.png"
    fig.savefig(path)
    return path


def boolean_bar(ax, x: np.ndarray, values: np.ndarray, title: str, xlabel: str = "episode",
                true_color: str = COLORS["blue"], false_color: str = COLORS["red"]) -> None:
    """One bar per `x`, only True or False: True goes up, False goes down.

    A False bar at height 0 would be invisible, so the two values are drawn on opposite sides of zero.
    `true_color` / `false_color` say which side is the good one (e.g. swap them when True means a failure).
    `x` is the coordinate of the bars (the episode numbers in every current metric).
    """
    values = np.asarray(values, dtype=bool)
    ax.bar(x, np.where(values, 1, -1), color=[true_color if v else false_color for v in values])
    ax.axhline(0, color=COLORS["grey"], lw=1)
    ax.set(ylim=(-1.2, 1.2), title=title)
    ax.set_yticks([-1, 1], labels=["False", "True"])
    ax.legend(handles=[Patch(color=true_color, label="True"), Patch(color=false_color, label="False")],
              loc="upper right")
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def boolean_pie(ax, values: np.ndarray, title: str, true_color: str = COLORS["blue"],
                false_color: str = COLORS["red"]) -> None:
    """Share of the entries whose value is True, over the total number of entries."""
    values = np.asarray(values, dtype=bool)
    total = len(values)
    n_true = int(values.sum())
    if total == 0:
        _empty(ax, title)
        return
    # zero-sized slices are dropped so 0 % / 100 % runs do not draw an empty wedge or a stray label
    counts = [(n_true, "True", true_color), (total - n_true, "False", false_color)]
    counts = [c for c in counts if c[0] > 0]
    ax.pie([c[0] for c in counts], labels=[c[1] for c in counts], colors=[c[2] for c in counts],
           autopct=lambda pct: f"{pct:.1f}%", startangle=90, counterclock=False,
           wedgeprops={"edgecolor": "white"})
    ax.set_title(f"{title}: {n_true}/{total} episodes ({100 * n_true / total:.1f}%)")


def plot_statistical(csv_path: str | Path, out_dir: str | Path, title: str = "") -> Path:
    data = _read_csv(csv_path)

    with _style():
        fig = Figure(figsize=(20, 4.2), layout="constrained")
        fig.suptitle(title)
        ax_success, ax_pie, ax_time, ax_latency = fig.subplots(1, 4)
        episodes = np.array(data.get("episode", []))

        if _has(data, "successes"):
            outcome = np.array([bool(v) for v in data["successes"]], dtype=bool)
            boolean_bar(ax_success, episodes, outcome, "Success per episode")
            boolean_pie(ax_pie, outcome, "Success rate")
        else:
            _empty(ax_success, "Success per episode")
            _empty(ax_pie, "Success rate")

        if _has(data, "task_completion_list", "task_completion_mean", "task_completion_unit"):
            task_completion_unit = next((u for u in reversed(data["task_completion_unit"]) if u), None)
            ax_time.plot(episodes, _floats(data["task_completion_list"]), marker="o", color=COLORS["sky"], label="completion_time")
            ax_time.plot(episodes, _floats(data["task_completion_mean"]), ls="--", color=COLORS["orange"], label="mean")
            ax_time.set(ylabel=task_completion_unit, title="Task completion time")
            ax_time.legend()
            _episodes(ax_time)
        else:
            _empty(ax_time, "Task completion time")

        if _has(data, "inference_latency_mean", "inference_latency_unit"):
            inference_latency_unit = next((u for u in reversed(data["inference_latency_unit"]) if u), None)
            episode_mean = _floats(data["inference_latency_mean"])
            ax_latency.plot(episodes, episode_mean, marker="o", label="episode mean", color=COLORS["light_yellow"])
            if not np.all(np.isnan(episode_mean)):
                ax_latency.axhline(np.nanmean(episode_mean), ls="--", color=COLORS["orange"], label=f"run mean {np.nanmean(episode_mean):.3f}")
            ax_latency.set(ylabel=inference_latency_unit, title="Inference latency")
            ax_latency.legend()
            _episodes(ax_latency)
        else:
            _empty(ax_latency, "Inference latency")

        return _save(fig, out_dir, "statistical")


def _joint_mean_errors(ax, data: dict, column: str, limit_column: str, title: str, ylabel: str, gripper: bool = False,
                       error_color: str = COLORS["red"], ok_color: str = COLORS["blue"]) -> None:
    """Mean value of each joint over all the episodes, against the threshold that flags an episode.

    A bar is drawn in `error_color` when its mean is above the threshold and in `ok_color` otherwise. The
    threshold is a dotted black line; `limit_column` holds one number (same for every joint) or one per joint.
    The bars only need `column`; without `limit_column` (CSVs written before it existed) the line is left out and
    a warning says so, instead of hiding the whole panel.
    """
    rows = [v for v in data.get(column, []) if v]
    if not rows:
        warnings.warn(f"{title!r}: no values in column {column!r}, panel left empty.", stacklevel=2)
        return _empty(ax, title)

    means = np.mean(np.array(rows, dtype=float), axis=0)
    limits = [v for v in data.get(limit_column, []) if v is not None]
    limit = np.broadcast_to(np.asarray(limits[-1], dtype=float), means.shape) if limits else None
    if limit is None:
        warnings.warn(f"{title!r}: column {limit_column!r} is missing from the CSV, plotting without the threshold line.", stacklevel=2)

    x = np.arange(len(means))
    names = [f"joint_{i}" for i in range(len(means) - gripper)] + ["gripper"] * gripper
    above = means > limit if limit is not None else np.zeros(len(means), dtype=bool)
    ax.bar(x, means, width=0.6, color=[error_color if a else ok_color for a in above])
    if limit is not None:
        if np.all(limit == limit[0]):
            ax.axhline(limit[0], color="black", ls=":", lw=2, label=f"threshold {limit[0]:g}")
        else:  # one threshold per joint: a dotted step through the bars
            ax.step(np.append(x - 0.5, x[-1] + 0.5), np.append(limit, limit[-1]), where="post", color="black", ls=":", lw=2, label="threshold")
        ax.legend(loc="upper right")
    ax.set_xticks(x, names, rotation=45, ha="right")
    ax.set(title=title, ylabel=ylabel, ylim=(0, max(means.max(), limit.max() if limit is not None else 0) * 1.3 or 1))


def _boolean_row(axes, data: dict, episodes: np.ndarray, flag_column: str, metric: str, titles: tuple[str, str, str],
                 joint_column: str, limit_column: str, ylabel: str, gripper: bool = False) -> None:
    """Bar of the boolean per episode, pie of its share and mean per joint against the threshold, in the colors of `metric`."""
    true_color, false_color = METRIC_COLORS[metric]
    bar_title, pie_title, joint_title = titles
    if _has(data, flag_column):
        known = [(episode, bool(v)) for episode, v in zip(episodes, data[flag_column]) if v is not None]
        known_episodes = np.array([e for e, _ in known])
        flags = np.array([f for _, f in known], dtype=bool)
        boolean_bar(axes[0], known_episodes, flags, bar_title, true_color=true_color, false_color=false_color)
        boolean_pie(axes[1], flags, pie_title, true_color=true_color, false_color=false_color)
    else:
        _empty(axes[0], bar_title)
        _empty(axes[1], pie_title)
    _joint_mean_errors(axes[2], data, joint_column, limit_column, joint_title, ylabel, gripper,
                       error_color=true_color, ok_color=false_color)


def _human_intervention_row(axes, data: dict, episodes: np.ndarray) -> None:
    """Time with a human per episode, share of the episodes with an intervention and when they happen in the episode."""
    ax_time, ax_pie, ax_when = axes
    true_color, false_color = METRIC_COLORS["human_intervention"]

    if _has(data, "human_intervention_sec"):
        ax_time.bar(episodes, _floats(data["human_intervention_sec"]), width=0.6, color=true_color)
        ax_time.set(ylabel="seconds", title="Human intervention time per episode")
        _episodes(ax_time)
    else:
        _empty(ax_time, "Human intervention time per episode")

    if _has(data, "human_interventions"):
        flags = np.array([bool(v) for v in data["human_interventions"] if v is not None], dtype=bool)
        boolean_pie(ax_pie, flags, "Human intervention rate", true_color=true_color, false_color=false_color)
    else:
        _empty(ax_pie, "Human intervention rate")

    # one point per detected interval: where it starts in the episode (x) and how long it lasts (y)
    points = [(episode, float(a), float(b) - float(a))
              for episode, intervals in zip(episodes, data.get("human_intervention_intervals", []))
              for a, b in (intervals or [])]
    if points:
        episode_of, starts, durations = (np.array(column) for column in zip(*points))
        scatter = ax_when.scatter(starts, durations, c=episode_of, cmap="viridis", s=40, alpha=0.8, edgecolors="white")
        colorbar = ax_when.get_figure().colorbar(scatter, ax=ax_when, label="episode")
        colorbar.ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax_when.set(xlabel="time in the episode (s)", ylabel="detection duration (s)", title="When the interventions happen", xlim=(0, None), ylim=(0, None))
    else:
        _empty(ax_when, "When the interventions happen", "no intervention detected" if _has(data, "human_intervention_intervals") else "no data yet")


def plot_operation(csv_path: str | Path, out_dir: str | Path, title: str = "") -> Path:
    data = _read_csv(csv_path)

    with _style():
        fig = Figure(figsize=(18, 16), layout="constrained")
        fig.suptitle(title)
        grid = fig.add_gridspec(4, 3)
        episodes = np.array(data.get("episode", []))

        _boolean_row([fig.add_subplot(grid[0, i]) for i in range(3)], data, episodes, "collision_detected", "collision",
                     ("Collision detected per episode", "Collision rate", "Collision: mean peak per joint (all episodes)"),
                     "collision_peaks", "collision_thresholds", "peak external torque (Nm)")
        _boolean_row([fig.add_subplot(grid[1, i]) for i in range(3)], data, episodes, "jerks_detected", "jerks",
                     ("Jerk detected per episode", "Jerk rate", "Jerk: mean peak per joint (all episodes)"),
                     "jerks_peaks", "jerks_thresholds", "peak |jerk| (rad/s³)", gripper=True)
        _boolean_row([fig.add_subplot(grid[2, i]) for i in range(3)], data, episodes, "reset_failed", "reset",
                     ("Reset failed per episode", "Reset failure rate", "Reset: mean joint error (all episodes)"),
                     "reset_joint_errors", "reset_tolerance", "absolute error", gripper=True)

        _human_intervention_row([fig.add_subplot(grid[3, i]) for i in range(3)], data, episodes)

        return _save(fig, out_dir, "operation")


def _purples(n: int) -> list:
    """`n` shades of purple, from light to dark (one per failure type in the pie)."""
    import matplotlib

    return [matplotlib.colormaps["Purples"](v) for v in np.linspace(0.35, 0.95, max(n, 1))][:n]


def plot_failure_analysis(csv_path: str | Path, out_dir: str | Path, title: str = "") -> Path:
    data = _read_csv(csv_path)

    with _style():
        fig = Figure(figsize=(21, 5), layout="constrained")
        fig.suptitle(title)
        ax, ax_pie, ax_scatter = fig.subplots(1, 3)

        if _has(data, "vlm_failure_type"):
            types = data["vlm_failure_type"]
            categories = list(FAILURE_DESCRIPTIONS)
            counts = [types.count(c) for c in categories]
            bars = ax.barh(categories, counts, color=COLORS["purple"])
            ax.bar_label(bars, padding=3)
            ax.invert_yaxis()
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set(xlabel="episodes", title=f"Failure type (n={len(types)})")

            # share of each failure type; replies outside the known types are grouped as "unclassified"
            slices = [(c, n) for c, n in zip(categories, counts) if n > 0]
            unclassified = sum(t not in categories for t in types)
            if unclassified:
                slices.append(("unclassified", unclassified))
            shades = _purples(len(slices))
            _, _, percents = ax_pie.pie([n for _, n in slices], labels=[c for c, _ in slices], colors=shades,
                                        autopct=lambda pct: f"{pct:.1f}%", startangle=90, counterclock=False,
                                        wedgeprops={"edgecolor": "white"}, textprops={"fontsize": 9})
            for text, (r, g, b, _) in zip(percents, shades):  # white percentage on the dark slices
                text.set_color("white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else "black")
            ax_pie.set_title(f"Failure type share ({len(types)} failed episodes)")

            # which episode had which failure type
            columns = categories + (["unclassified"] if unclassified else [])
            episodes = data.get("episode", list(range(1, len(types) + 1)))
            x = [columns.index(t if t in categories else "unclassified") for t in types]
            ax_scatter.scatter(x, episodes, s=70, color=COLORS["purple"], edgecolors="white", zorder=3)
            ax_scatter.set_xticks(range(len(columns)), columns, rotation=30, ha="right")
            ax_scatter.set_xlim(-0.5, len(columns) - 0.5)
            ax_scatter.yaxis.set_major_locator(MaxNLocator(integer=True))
            ax_scatter.set(xlabel="failure type", ylabel="episode", title="Failure type per episode")
        else:
            _empty(ax, "Failure type")
            _empty(ax_pie, "Failure type share")
            _empty(ax_scatter, "Failure type per episode")

        return _save(fig, out_dir, "failure_analysis")


def plot_long_horizon(csv_path: str | Path, out_dir: str | Path, title: str = "") -> Path:
    data = _read_csv(csv_path)

    with _style():
        fig = Figure(figsize=(20, 4.2), layout="constrained")
        fig.suptitle(title)
        ax_rate, ax_length, ax_position, ax_time = fig.subplots(1, 4)
        episodes = np.array(data.get("episode", []))

        for ax, column, label, name in ((ax_rate, "subtask_completion_rate", "fraction of subtasks", "Subtask completion rate"),
                                        (ax_length, "average_completed_sequence_length", "subtasks", "Average completed sequence length")):
            if _has(data, column):
                ax.plot(episodes, _floats(data[column]), marker="o", color=COLORS["magenta"])
                ax.set(ylabel=label, title=name)
                _episodes(ax)
            else:
                _empty(ax, name)

        positions = [(p, s) for p, s in zip(data.get("failure_position", []),
                                            data.get("failure_subtask", [None] * len(data.get("failure_position", [])))) if p]
        if positions:
            names = dict(sorted(positions))
            labels = [textwrap.fill(f"{p}. {names[p]}" if names[p] else str(p), 14) for p in names]
            counts = [sum(p == q for q, _ in positions) for p in names]
            bars = ax_position.bar(labels, counts, color=COLORS["magenta"])
            ax_position.bar_label(bars, padding=3)
            ax_position.yaxis.set_major_locator(MaxNLocator(integer=True))
            ax_position.set(ylabel="episodes", title="Failure positions (first failed subtask)")
        else:
            _empty(ax_position, "Failure positions")

        failed = [(e, t) for e, t in zip(data.get("episode", []), data.get("failure_time_s", [])) if t not in (None, "")]
        if failed:
            ax_time.scatter(*zip(*failed), s=70, color=COLORS["magenta"], edgecolors="white", zorder=3)
            ax_time.set(ylabel="seconds from episode start", title="Failure time per episode")
            _episodes(ax_time)
            ax_time.set_xlim(episodes.min() - 0.5, episodes.max() + 0.5)  # every episode; the ones without failure stay empty
        else:
            _empty(ax_time, "Failure time per episode")

        return _save(fig, out_dir, "long_horizon")
