"""Runs the eval pipeline offline, on episodes already recorded on the real arm.

Each sub-folder of `--from_dir` is a recorded session. Each episode K has a folder `ep_{K}/` with `video.mp4`,
`before.png`, `after.png` and, for finished episodes, `statistical_results.json` / `operation_results.json` (arm
metrics measured live). Old recordings keep the video and images in the session folder (`ep{K}.mp4`,
`ep{K}_before.png`, `ep{K}_after.png`); both layouts are accepted.
The vision metrics (success rate, long horizon, failure analysis) are recomputed; the arm metrics (latency, completion
time, collision, jerks, reset) are imported from the JSONs. All episodes go into a single new run.

    uv run -m examples.eval_from_dir --from_dir eval_results/1_Eval_Folder_Test
    uv run -m examples.eval_from_dir --no_failure_analysis    # skip the VLM
"""

from __future__ import annotations

import argparse
import json
import re
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

from eval_vla.config import SetupConfig
from eval_vla.metrics.drift import Drift
from eval_vla.metrics.failure_analysis import FailureAnalysis
from eval_vla.metrics.long_horizon import LongHorizon
from eval_vla.metrics.operation import COLLISION_RESIDUAL_THRESHOLDS, Operation
from eval_vla.metrics.statistical import Statistical
from eval_vla.vision.camera import load_image
from eval_vla.vision.roi_selector import RoiSelector, episode_rois_path

CALIBRATION_DIR = Path(__file__).resolve().parents[1] / "calibration"
TASK_NAME = "Organize_the_table"

FALLBACK_CONFIG = dict(
    robot_embodiment={"manufacturer": "Trossen", "model": "WidowX", "dof": 6, "end_effector": "Precision Gripper"},
    camera_configuration={"count": 3, "positions": ["wrist", "front", "high"], "resolution": [640, 480], "wrist": True},
    action_space={"type": "end_effector_pose", "dim": 7},
    control_frequency=10.0,
    object_set={"count": 1, "materials": ["plastic"], "seen_in_training": True},
    scene_layout={"workspace_m": "Grey Table with 100 meters", "lighting": "indoor"},
    reset_procedure="VLA",
    success_criteria="objects inside the tots",
    model_name="openpi-finetune",
    experiment_name="Test-Metrics",
    task_name=TASK_NAME,
    perturbation_type=None,
    wandb=True,
    wandb_project="eval_vla",
)


def _natural_key(text: str) -> list:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", text)]


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def _episode_files(folder: Path, k: int) -> tuple[Path, Path, Path] | None:
    """(video, before, after) of episode `k`: the current layout keeps them in `ep_<k>/` as `video.mp4`,
    `before.png`, `after.png`; old recordings keep them in the session folder as `ep<k>.mp4`, `ep<k>_before.png`,
    `ep<k>_after.png`. None if the episode has no video in either layout."""
    ep_dir = folder / f"ep_{k}"
    if (ep_dir / "video.mp4").exists():
        return ep_dir / "video.mp4", ep_dir / "before.png", ep_dir / "after.png"
    if (folder / f"ep{k}.mp4").exists():
        return folder / f"ep{k}.mp4", folder / f"ep{k}_before.png", folder / f"ep{k}_after.png"
    return None


def load_drift_episode(video: Path) -> dict | None:
    """`drift_episode.npz` (state, actions, prompt and, optionally, the cameras) saved by `examples.eval` next to the
    video of the episode. Old recordings do not have it."""
    path = video.parent / "drift_episode.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        return dict(data)


def discover_episodes(source: Path) -> list[dict]:
    """Lists the complete episodes (video + before + after) of every session folder, in recording order.

    Accepts both layouts (see `_episode_files`), so new and old recordings can be evaluated together.
    """
    episodes = []
    for folder in sorted((p for p in source.iterdir() if p.is_dir()), key=lambda p: _natural_key(p.name)):
        numbers = {int(m.group(1)) for p in folder.iterdir()
                   if (m := re.fullmatch(r"ep_(\d+)", p.name) if p.is_dir() else re.fullmatch(r"ep(\d+)\.mp4", p.name))}
        for k in sorted(numbers):
            files = _episode_files(folder, k)
            if files is None:
                print(f"[skip] {folder.name}/ep{k}: no video")
                continue
            video, before, after = files
            if not (before.exists() and after.exists()):
                print(f"[skip] {folder.name}/ep{k}: missing {'before' if not before.exists() else 'after'} image")
                continue
            ep_dir = folder / f"ep_{k}"
            stat_json = _read_json(ep_dir / "statistical_results.json")
            op_json = _read_json(ep_dir / "operation_results.json")
            if stat_json is None or op_json is None:
                print(f"[warn] {folder.name}/ep{k}: no recorded arm metrics (episode interrupted?)")
            episodes.append({"source": f"{folder.name}/ep{k}", "video": video, "before": before, "after": after,
                             "stat_json": stat_json, "op_json": op_json, "drift": load_drift_episode(video)})
    return episodes


UNIT_SECONDS = {"sec": 1, "min": 60, "hour": 3600}


def _normalize(metric: dict, prefix: str) -> dict:
    """Old recordings name the columns `<prefix>_sec_<stat>`; the current ones use `<prefix>_<stat>` + `<prefix>_unit`."""
    renamed = {key.replace(f"{prefix}_sec_", f"{prefix}_"): value for key, value in metric.items()}
    if any(f"{prefix}_sec_" in key for key in metric):
        renamed[f"{prefix}_unit"] = "sec"
    return renamed


def import_statistical(stats: Statistical, metrics: dict) -> None:
    """Loads the recorded latency and completion time of one episode into `stats`.

    Latency statistics are per episode (over all its steps), so they are copied as recorded. The completion time is
    fed to `task_completion_time`, so that its mean/median/std accumulate over the whole run (the recorded ones only
    accumulate inside each session folder).
    """
    if latency := metrics.get("inference_latency"):
        latency = _normalize(latency, "inference_latency")
        latency.pop("inference_latency_p95", None)  # not part of the current metric
        stats._results["inference_latency"] = latency

    if completion := metrics.get("task_completion_time"):
        completion = _normalize(completion, "task_completion")
        unit = completion.get("task_completion_unit", "sec")
        stats.task_completion_time(0.0, completion["task_completion_list"] * UNIT_SECONDS[unit], unit=unit)


def reapply_collision_thresholds(collision: dict | None, old_default: float = 3.0) -> None:
    """Applies the current `COLLISION_RESIDUAL_THRESHOLDS` to a recorded `collision_rate`, in place.

    Only recordings made with the old default threshold (every joint at `old_default` Nm) are touched; a calibrated
    threshold is a deliberate choice and stays. The episode is recomputed from `collision_peaks`: it is a collision if
    some joint peaked above its new threshold. The live check also asks for `collision_min_samples` consecutive samples,
    which the recording does not keep, so this is a bit more permissive. `collision_streaks` stay as recorded.
    """
    if not collision or "collision_peaks" not in collision:
        return
    if set(collision.get("collision_thresholds", [])) != {old_default}:
        return
    peaks = np.array(collision["collision_peaks"], dtype=float)
    thresholds = np.array(COLLISION_RESIDUAL_THRESHOLDS, dtype=float)
    collision["collision_thresholds"] = thresholds.tolist()
    collision["collision_detected"] = bool((peaks > thresholds).any())


def build_config(source: Path, episodes: list[dict]) -> SetupConfig:
    recorded = next((e["stat_json"]["config"] for e in episodes if e["stat_json"]), None)
    config = dict(recorded or FALLBACK_CONFIG)
    config["experiment_name"] = f"{source.name}_offline"
    return SetupConfig(**config)


def main(from_dir: str = "eval_results/1_Eval_Folder_Test", window_s: float = 30.0, debug_video: bool = False,
         human_intervention: bool = False, no_failure_analysis: bool = False, vlm_model: str | None = None,
         rois_dir: str | None = None, drift_reference: str | None = "reference.npz") -> None:
    start_eval_time = time.perf_counter()
    source = Path(from_dir)
    episodes = discover_episodes(source)
    if not episodes:
        raise SystemExit(f"No complete episodes found in {source}")
    print(f"Found {len(episodes)} complete episodes in {source}")

    config = build_config(source, episodes)
    run_dir = Path("eval_results") / f"{config.experiment_name}_{datetime.now():%d-%m_%H:%M:%S}"

    stats = Statistical(config, run_dir=run_dir, name="statistical")
    operation = Operation(config, episodes=len(episodes), run_dir=run_dir, name="operation")
    long_horizon = LongHorizon(config, run_dir=run_dir, name="long_horizon")
    drift = Drift(config, drift_reference, run_dir=run_dir, name="drift") if drift_reference and Path(drift_reference).exists() else None
    if drift is None:
        print(f"[drift] reference {drift_reference!r} not found: drift metrics skipped")
    elif not any(e["drift"] for e in episodes):
        print("[drift] no episode has drift_episode.npz (recorded by examples.eval): drift metrics skipped")
        drift = None

    # one set of ROIs per episode, in calibration/<task>/<run name>/ (or reused from --rois_dir)
    rois_dir = Path(rois_dir) if rois_dir else CALIBRATION_DIR / TASK_NAME / run_dir.name

    successes, failed_eps = 0, []
    for ep, episode in enumerate(episodes):
        tag = f"[ep{ep} {episode['source']}]"
        try:
            before_task_image = load_image(episode["before"])
            after_task_image = load_image(episode["after"])
            rois = RoiSelector.load_or_create(episode_rois_path(rois_dir, ep), ["table", "container"], before_task_image)

            # arm metrics measured live on the robot
            if episode["stat_json"]:
                import_statistical(stats, episode["stat_json"]["metrics"])
            if episode["op_json"]:
                operation._results.update(episode["op_json"]["metrics"])
                reapply_collision_thresholds(operation._results.get("collision_rate"))
                if reset := operation._results.get("reset_failure_rate"):
                    reset.setdefault("reset_tolerance", 0.1)  # old recordings predate this field; 0.1 is the default tolerance

            if human_intervention:
                print(tag, "human_intervention_rate:", operation.human_intervention_rate(episode["video"]))
          
            result = stats.success_rate(before_task_image, after_task_image, TASK_NAME, "model_segmentation",
                                        rois=rois)
            
            success = bool(stats.success_rate_value)
            successes += success
            print(tag, "success:", success, "| before:", result["task_before"][-1], "| after:", result["task_after"][-1])

            print(tag, "long_horizon:", long_horizon.subtask_completion_rate(episode["video"])["episode_subtask_completion_rate"])
            long_horizon.average_completed_sequence_length()
            long_horizon.failure_position_distribution()

            if drift is not None:
                if episode["drift"] is None:
                    print(tag, "[warn] no drift_episode.npz: drift skipped")
                else:
                    print(tag, "contract:", drift.contract(episode["drift"]))
                    print(tag, "state_drift:", drift.state_drift(episode["drift"]))
                    print(tag, "action_drift:", drift.action_drift(episode["drift"]))
                    drift.end_episode(source=episode["source"])

            long_horizon.end_episode(source=episode["source"])
            stats.end_episode(source=episode["source"])
            operation.end_episode(source=episode["source"])

            if not success and not no_failure_analysis:
                analysis = FailureAnalysis(config, episode["video"], window_s=window_s, debug_video=debug_video,
                                           vlm_model=vlm_model, run_dir=run_dir, name="failure_analysis")
                print(tag, "vlm_failure_type:", analysis._results["vlm_failure_type"])

                analysis.end_episode(episode=ep + 1, source=episode["source"])
            
        except Exception:
            failed_eps.append(episode["source"])
            print(tag, "ERROR:")
            traceback.print_exc()
            stats._results, operation._results, long_horizon._results = {}, {}, {}
            if drift is not None:
                drift._results = {}

    # final graphs, from the CSVs with every episode of the run
    for family in (stats, operation, long_horizon):
        family._save_graphs()

    print(f"\nEpisodes: {len(episodes)} | successes: {successes} | errors: {len(failed_eps)} {failed_eps or ''}")
    eval_time = time.perf_counter() - start_eval_time
    print(f"Final eval time: {eval_time:.3f} segundos ({eval_time / 60:.2f} minutos)")
    print("Results and graphs in", run_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--from_dir", default="eval_results/1_Eval_Folder_Test", help="folder with the recorded sessions")
    parser.add_argument("--window_s", type=float, default=30.0, help="seconds at the end of a failed episode sent to the VLM")
    parser.add_argument("--debug_video", action="store_true", help="save the frames sent to the VLM (next to the source video)")
    parser.add_argument("--human_intervention", action="store_true", help="also run human intervention detection on the videos")
    parser.add_argument("--rois_dir", default=None, help="folder with rois_ep<K>.json to reuse (default: a new "
                        "calibration/<task>/<run name>/, filled with the ROIs created for each episode)")
    parser.add_argument("--no_failure_analysis", action="store_true", help="skip the VLM failure analysis")
    parser.add_argument("--vlm_model", default=None, help="Ollama model for the failure analysis (default of the package if omitted)")
    main(**vars(parser.parse_args()))
