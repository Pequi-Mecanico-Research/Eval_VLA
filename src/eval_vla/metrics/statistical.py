from __future__ import annotations

import math
import numpy as np
import time
import warnings
from statistics import NormalDist
from pathlib import Path

from ..base import EvalVLA, metric
from ..config import SetupConfig
from ..plots import plot_statistical
from ..foundation_models.open_vocab_detection import ObjectDetection
from ..tasks import TASKS, resolve_task_name

SUCCESS_PROMPT = ["Toy Cube"]
SUCCESS_MODEL = "sam3"
SUCCESS_CONF = 0.5


_UNITS = {"ms": 1 / 1000, "sec": 1, "min": 60, "hour": 3600}  # seconds per unit


def _seconds_per_unit(unit: str) -> float:
    if unit not in _UNITS:
        raise ValueError(f"Unknown unit {unit!r}. Supported: {list(_UNITS)}")
    return _UNITS[unit]


def _round(value: float, precision: int) -> float:
    """Converts numpy scalars to float and rounds them for the report."""
    return round(float(value), precision)


class Statistical(EvalVLA):
    """Statistical reporting.

    Success rate with 95% binomial confidence intervals.

    Task completion time (mean and standard deviation, in seconds).

    Inference latency on the deployed hardware (mean and p95, in milliseconds).
"""
    def __init__(self, config: SetupConfig, output_dir: str | Path = "eval_results",
                 run_dir: str | Path | None = None, name: str | None = None):
        super().__init__(config, output_dir, run_dir, name)
        
        self.detector: ObjectDetection | None = None
        self.success_rate_value: bool = None
        self.task_before: list = []
        self.task_after: list = []

        self.task_completion_list: list = []
        self.task_completion_mean: float = None
        self.task_completion_median: float = None
        self.task_completion_std: float = None

        self.inference_latency_list: list = []
        self._latency_episode: int = 0
        self.inference_latency_mean: float = None
        self.inference_latency_median: float = None
        self.inference_latency_std: float = None
        self.inference_latency_p95: float = None


    def _save_graphs(self) -> None:
        plot_statistical(self.csv_path, self.output_dir, self.config.experiment_name)


    @metric
    def success_rate(self, before_task_image: np.ndarray, after_task_image: np.ndarray, task_name: str="Organize_the_table", task_mode: str="model_segmentation", prompt: list[str] = SUCCESS_PROMPT, rois = None, model_name: str = SUCCESS_MODEL, model_weights: str | Path | None = None, image_dim: int | None = None, conf: float | None = SUCCESS_CONF) -> dict[str, float]:
        """Checks whether the policy moved the objects from the table into the container.

        Modes (`task_mode`):
            - "model_segmentation": counts the objects in `prompt` inside the ROIs with `model`,
              in `before_task_image` and `after_task_image`. Needs `prompt` and `rois`.

        Args:
            task_name: Task being evaluated (currently only "Organize_the_table"). Variations in case,
                separators and small typos are accepted (see `tasks.resolve_task_name`). Unknown names
                emit a warning and count as failure.
            task_mode: Only "model_segmentation" is supported.
            before_task_image: Table image right before the policy acts.
            after_task_image: Table image right after the policy acts.
            prompt: Names/descriptions of the objects to segment (default `["Toy Cube"]`).
            rois: Regions of interest where the objects start (table) and end (container).
            model_name: Detection model used in "model_segmentation": "sam3", "yoloworld" or "yoloe".
            model_weights: Path to the model_weights file (e.g. `sam3.pt`) of `model`, used in "model_segmentation".
                If None, looks for `model_model_weights/<model>.pt` inside the package, which is not shipped
                with the pip install; download it first (see the root README). Only read the first time
                the detector is created. "yoloworld" model_weights are downloaded to this path if missing.
            image_dim: Inference size of `model`, used in "model_segmentation". If None, uses 644 for "sam3" and
                640 for "yoloworld" (multiples of their strides). Only read the first time the detector is created.
            conf: Minimum confidence of a detection, used in "model_segmentation" (default 0.5). If None, uses the model
                default: 0.25 for "sam3" and "yoloe", 0.5 for "yoloworld". Only read the first time the detector is created.

        Returns:
            dict with `successes` (bool), `objects_on_table_before` and
            `objects_in_container_after` (int, or None for unknown tasks).

        Raises:
            ValueError: If `task_mode` is not supported.
        """
        if task_mode != "model_segmentation":
            raise ValueError(f"Unknown task_mode {task_mode!r}. Supported: 'model_segmentation'")

        if resolve_task_name(task_name) == "Organize_the_table":
            self.detector = self.detector or ObjectDetection("image", model_name=model_name, model_weights=model_weights, image_dim=image_dim, conf=conf)
            before = self.detector.run(before_task_image, prompt, rois)
            after = self.detector.run(after_task_image, prompt, rois)
            self.success_rate_value = 0 < before["table"] == after["container"]
            self.task_before.append(before)
            self.task_after.append(after)
        else:
            warnings.warn(f"Unknown task {task_name!r}, counting as failure. Known tasks: {list(TASKS)}", stacklevel=3)
            self.success_rate_value = False
            before = None
            after = None

        return {
            "successes": self.success_rate_value,
            "task_before": self.task_before,
            "task_after": self.task_after,
        }


    @metric
    def task_completion_time(self, start_task_time: float, end_task_time: float, unit: str = "min", precision: int = 3) -> dict[str, float]:
        """Measures how long the policy took to finish the episode and accumulates statistics across episodes.

        Call once per episode, after the policy stops acting.

        Args:
            start_task_time: Episode start, from `time.perf_counter()`, in seconds.
            end_task_time: Episode end, from `time.perf_counter()`, in seconds.
            unit: Unit of the returned durations: "sec", "min" or "hour". Use the same one in every episode.
            precision: Decimal places used to round the returned values.

        Returns:
            dict with `task_completion_list` (duration of this episode),
            `task_completion_mean`, `_median` and `_std` over all episodes so far, and
            `task_completion_unit` (`unit`).
        """
        self.task_completion_list.append((end_task_time - start_task_time) / _seconds_per_unit(unit))
        self.task_completion_mean = np.mean(self.task_completion_list)
        self.task_completion_median = np.median(self.task_completion_list)
        self.task_completion_std = np.std(self.task_completion_list)

        return {
            "task_completion_list": _round(self.task_completion_list[-1], precision),
            "task_completion_mean": _round(self.task_completion_mean, precision),
            "task_completion_median": _round(self.task_completion_median, precision),
            "task_completion_std": _round(self.task_completion_std, precision),
            "task_completion_unit": unit,
        }


    @metric
    def inference_latency(self, start_inference_time: float, end_inference_time: float, unit: str = "ms", steps_per_episode: int = 0, precision: int = 3) -> dict[str, float]:
        """Measures the policy inference time of one step and accumulates statistics over the episode.

        Call once per policy step, wrapping only the policy call.

        Args:
            start_inference_time: Time right before the policy call, from `time.perf_counter()`, in seconds.
            end_inference_time: Time right after the policy call, from `time.perf_counter()`, in seconds.
            unit: Unit of the returned latencies: "ms" (default), "sec", "min" or "hour". Use the same one in every step.
            steps_per_episode: Optional. The accumulated latencies restart at every `end_episode`; if given, they also
                restart after this many steps.
            precision: Decimal places used to round the returned values.

        Returns:
            dict with `inference_latency_list` (latency of this step), and
            `inference_latency_mean`, `_median`, `_std` and `_p95` of the latencies accumulated in this episode,
            and `inference_latency_unit` (`unit`).

        Raises:
            ValueError: If `unit` is not supported.
        """
        if self._latency_episode != self._episode or (steps_per_episode and len(self.inference_latency_list) >= steps_per_episode):
            self.inference_latency_list = []
            self._latency_episode = self._episode

        self.inference_latency_list.append((end_inference_time - start_inference_time) / _seconds_per_unit(unit))
        self.inference_latency_mean = np.mean(self.inference_latency_list)
        self.inference_latency_median = np.median(self.inference_latency_list)
        self.inference_latency_std = np.std(self.inference_latency_list)
        self.inference_latency_p95 = np.percentile(self.inference_latency_list, 95)
        
        return {
            "inference_latency_list": _round(self.inference_latency_list[-1], precision),
            "inference_latency_mean": _round(self.inference_latency_mean, precision),
            "inference_latency_median": _round(self.inference_latency_median, precision),
            "inference_latency_std": _round(self.inference_latency_std, precision),
            "inference_latency_p95": _round(self.inference_latency_p95, precision),
            "inference_latency_unit": unit,
        }
