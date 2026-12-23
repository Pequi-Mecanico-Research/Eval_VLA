"""Runs every metric family on the same episodes and plots their CSVs (graphs are refreshed after each episode).

    uv run -m examples.full_eval --n_episodes 3 --steps_per_episode 50 --ip 192.168.1.2
    uv run -m examples.full_eval --no_driver    # no arm connected: uses FakeDriver
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import trossen_arm

from examples.operation_eval import JOINT_NAMES
from examples.widowx_driver_probe import connect_driver
from eval_vla.config import SetupConfig
from eval_vla.metrics.failure_analysis import FailureAnalysis
from eval_vla.metrics.long_horizon import LongHorizon
from eval_vla.metrics.operation import Operation
from eval_vla.metrics.statistical import Statistical
from eval_vla.vision.camera import Camera
from eval_vla.vision.roi_selector import RoiSelector, episode_rois_path
from eval_vla.vision.viewer import make_viewer

CALIBRATION_DIR = Path(__file__).resolve().parents[1] / "calibration"


def fake_policy(obs):
    """Simulates a policy step at the control frequency."""
    time.sleep(0.1)
    return [0.0] * 7


class FakeDriver:
    """Stands in for the arm driver when it is not connected: a still arm at the reset pose, with no efforts."""

    def get_robot_output(self):
        zeros = [0.0] * 7
        arm = SimpleNamespace(**dict.fromkeys(("positions", "velocities", "accelerations", "efforts", "external_efforts"), zeros[:6]))
        return SimpleNamespace(header=SimpleNamespace(timestamp=time.perf_counter() * 1e6),
                               joint=SimpleNamespace(arm=arm, all=SimpleNamespace(positions=zeros, velocities=zeros, accelerations=zeros)))

    def get_all_positions(self):
        return [0.0] * 7

    get_all_external_efforts = get_friction_constant_terms = get_friction_coulomb_coefs = get_friction_viscous_coefs = get_all_positions

    def get_friction_transition_velocities(self):
        return [1.0] * 7  # divisor in the friction model

    def get_end_effector(self):
        return trossen_arm.StandardEndEffector.wxai_v0_base


def main(n_episodes: int = 5, steps_per_episode: int = 50, ip: str = "192.168.1.2", window_s: float = 30.0,
         debug_video: bool = False, viewer: str = "rerun", use_driver: bool = False, judge: str = "ollama",
         robometer_url: str = "http://localhost:8000") -> None:
    start_eval_time = time.perf_counter()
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
        experiment_name="Test-Metrics",
        task_name=task_name,
        perturbation_type=None,  # list of: object, layout, camera, lighting, background, initial_state, sensor_noise
        wandb=True,
        wandb_project="eval_vla"
    )

    # one folder for the whole run: <name>_episodes.csv / <name>.png per family
    run_dir = Path("eval_results") / f"{config.experiment_name}_{datetime.now():%d-%m_%H:%M:%S}"

    stats = Statistical(config, run_dir=run_dir, name="statistical")
    operation = Operation(config, episodes=n_episodes, run_dir=run_dir, name="operation")
    long_horizon = LongHorizon(config, run_dir=run_dir, name="long_horizon", judge=judge, robometer_url=robometer_url)

    camera = Camera(2).open()
    use_driver = False
    view = make_viewer(viewer, camera)
    driver = connect_driver(ip) if use_driver else FakeDriver()
    rois_dir = CALIBRATION_DIR / task_name / run_dir.name  # one set of ROIs per episode: rois_ep<K>.json + rois_preview_ep<K>.png

    for ep in range(n_episodes):
        episode_dir = stats.episode_dir(ep)
        video_path = episode_dir / "video.mp4"
        before_task_image = camera.capture(episode_dir / "before.png")
        rois = RoiSelector.load_or_create(episode_rois_path(rois_dir, ep), ["table", "container"], before_task_image)
        view.log_rois(rois)
        camera.start_recording(video_path, preview=view.preview)

        start_time = time.perf_counter()
        for step in range(steps_per_episode):
            inference_start = time.perf_counter()
            fake_policy(obs=None)
            latency = stats.inference_latency(inference_start, time.perf_counter(), steps_per_episode=steps_per_episode)

            external_efforts = dict(zip(JOINT_NAMES, (round(e, 2) for e in driver.get_all_external_efforts())))
            collision = operation.collision_rate(driver, mode="gmo" if use_driver else "driver")  # a fake arm has no torques to model
            jerks = operation.jerks_rate(driver)

            view.update(
                external_effort=external_efforts,
                gmo_residual=dict(zip(JOINT_NAMES, operation.gmo_residual)),
                jerk=dict(zip(JOINT_NAMES, operation.jerks_values)),
            )

        # per-step metrics: printed once, with the values of the last step
        print(f"[ep{ep}] inference_latency:", latency)
        print(f"[ep{ep}] collision_rate:", collision)
        print(f"[ep{ep}] jerks_rate:", jerks)
        print(f"[ep{ep}] task_completion_time:", stats.task_completion_time(start_time, time.perf_counter()))
        

        after_task_image = camera.capture(episode_dir / "after.png")
        camera.stop_recording()

        print(f"[ep{ep}] success_rate:", stats.success_rate(before_task_image, after_task_image, task_name, "model_segmentation", rois=rois))
        print(f"[ep{ep}] reset_failure_rate:", operation.reset_failure_rate(driver))
        print(f"[ep{ep}] human_intervention_rate:", operation.human_intervention_rate(video_path))

        
        print(f"[ep{ep}] subtask_completion_rate:", long_horizon.subtask_completion_rate(video_path))
        print(f"[ep{ep}] average_completed_sequence_length:", long_horizon.average_completed_sequence_length())
        print(f"[ep{ep}] failure_position_distribution:", long_horizon.failure_position_distribution())

        stats.end_episode()
        operation.end_episode()
        long_horizon.end_episode()

        if not stats.success_rate_value:
            analysis = FailureAnalysis(config, video_path, window_s=window_s, debug_video=debug_video, run_dir=run_dir, name="failure_analysis")
            print(f"[ep{ep}] vlm_failure_type:", analysis._results["vlm_failure_type"])
            analysis.end_episode(episode=ep + 1)

    view.close()
    camera.close()
    eval_time = time.perf_counter() - start_eval_time
    print(f"Final eval time: {eval_time:.3f} segundos ({eval_time / 60:.2f} minutos)")
    print("Results and graphs in", run_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_episodes", type=int, default=2)
    parser.add_argument("--steps_per_episode", type=int, default=50)
    parser.add_argument("--ip", default="192.168.1.2")
    parser.add_argument("--window_s", type=float, default=30.0, help="seconds at the end of a failed episode sent to the VLM")
    parser.add_argument("--debug_video", action="store_true", help="save the frames sent to the VLM")
    parser.add_argument("--judge", choices=["ollama", "robometer"], default="ollama", help="who judges subtask completion from the video")
    parser.add_argument("--robometer_url", default="http://localhost:8000", help="Robometer eval server, used with --judge robometer")
    parser.add_argument("--viewer", choices=["opencv", "rerun"], default=argparse.SUPPRESS)
    parser.add_argument("--no_driver", dest="use_driver", action="store_false", help="use a fake driver (arm not connected)")
    main(**vars(parser.parse_args()))
