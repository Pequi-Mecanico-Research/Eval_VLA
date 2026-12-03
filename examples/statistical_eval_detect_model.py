from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from eval_vla.config import SetupConfig
from eval_vla.metrics.statistical import Statistical
from eval_vla.vision.camera import Camera
from eval_vla.vision.viewer import make_viewer
from eval_vla.vision.roi_selector import RoiSelector

CALIBRATION_DIR = Path(__file__).resolve().parents[1] / "calibration"



def fake_policy(obs):
    """Simula a inferência de um VLA (5-15 ms)."""
    time.sleep(random.uniform(0.005, 0.015))
    return [0.0] * 7


def _numeric(metric: dict) -> dict[str, float]:
    """The viewer plots numbers only: drops the `*_unit` strings the metrics now return."""
    return {k: v for k, v in metric.items() if isinstance(v, (int, float))}


def main(n_episodes: int = 2, steps_per_episode: int = 10, viewer: str = "rerun") -> None:
    task_name = "Organize_the_table"

    config = SetupConfig(
        robot_embodiment={"manufacturer": "Trossen", "model": "WidowX", "dof": 6, "end_effector": "Precision Gripper"},
        camera_configuration={"count": 3, "positions": ["wrist", "front", "high"], "resolution": [640, 480], "wrist": True},
        action_space={"type": "end_effector_pose", "dim": 7},
        control_frequency=10.0,
        object_set={"count": 1, "materials": ["plastic"], "seen_in_training": True},
        scene_layout={"workspace_m": "Grey Table with 100 meters", "lighting": "indoor"},
        reset_procedure="VLA",
        success_criteria="objects inside the tots",
        model_name="openpi-finetune",
        experiment_name="Changing_cube_locations",
        task_name=task_name,
        perturbation_type=None,  
    )

    stats = Statistical(config)

    camera = Camera(0).open()
    view = make_viewer(viewer, camera)

    rois_path = CALIBRATION_DIR / task_name / "rois.json"

    rois = RoiSelector.load_or_create(rois_path, ["table", "container"], lambda: camera.capture(stats.output_dir / "roi_image.png", countdown_s=2))
    view.log_rois(rois)

    for ep in range(n_episodes):
        
        before_task_image = camera.capture(stats.episode_dir(ep) / "before.png")
        camera.start_recording(stats.episode_dir(ep) / "video.mp4", preview=view.preview)
        
        start_time = time.perf_counter()
        for _ in range(steps_per_episode):
            inference_start = time.perf_counter()

            fake_policy(obs=None)

            latency = stats.inference_latency(inference_start, time.perf_counter(), steps_per_episode=steps_per_episode)
            view.update(inference_latency=_numeric(latency))

        completion = stats.task_completion_time(start_time, time.perf_counter())
        view.update(task_completion=_numeric(completion))

        camera.wait_for_enter(f"Episode {ep}: press Enter to run (Adicione os objetos ao Tot antes de finalizar a task.)...", on_tick=view.update)
        
        after_task_image = camera.capture(stats.episode_dir(ep) / "after.png")
        camera.stop_recording()

        result = stats.success_rate(before_task_image, after_task_image, task_name, "model_segmentation", rois=rois)
        view.update(success_rate={"successes": float(result["successes"])})

        stats.end_episode()

    view.close()
    camera.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_episodes", type=int, default=2)
    parser.add_argument("--steps_per_episode", type=int, default=5)
    parser.add_argument("--viewer", choices=["opencv", "rerun"], default=argparse.SUPPRESS)
    main(**vars(parser.parse_args()))
