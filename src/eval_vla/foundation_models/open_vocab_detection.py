from __future__ import annotations

import os
import re
import warnings
from datetime import datetime
from pathlib import Path

import cv2

os.environ["QT_QPA_FONTDIR"] = "/usr/share/fonts/truetype/dejavu"
import numpy as np
from torchvision.ops import nms

warnings.filterwarnings("ignore", category=UserWarning, message=r"The '(repr|frozen)' attribute with value \w+ was provided to the `Field\(\)` function")


def _patch_clip_tokenizer() -> None:
    """SAM3 (ultralytics) calls `SimpleTokenizer()(texts, context_length=...)`, which only exists in Ultralytics' CLIP fork.

    The PyPI `openai-clip` has the same tokenizer without `__call__`, so add it (same behavior as `clip.tokenize`).
    """
    import clip

    tokenizer = clip.simple_tokenizer.SimpleTokenizer
    if "__call__" not in vars(tokenizer):
        tokenizer.__call__ = lambda self, texts, context_length=77: clip.tokenize(texts, context_length=context_length, truncate=True)


_patch_clip_tokenizer()

WEIGHTS_DIR = Path(__file__).parent / "model_weights"
MODEL_WEIGHTS = {
    "sam2": WEIGHTS_DIR / "sam2.1_b.pt", 
    "sam3": WEIGHTS_DIR / "sam3.pt",
    "yoloworld": WEIGHTS_DIR / "yolov8x-world.pt", 
    "yoloe": WEIGHTS_DIR / "yoloe-26x-seg.pt", 
}
MODEL_image_dim = {"sam2": 640, "sam3": 644, "yoloworld": 640, "yoloe": 640}
# default `conf` of the YOLO models, the same in image and video mode (the SAM models are set in `__init__`)
MODEL_CONF = {"yoloworld": 0.5, "yoloe": 0.25}


def frames_to_intervals(signal, fps, min_dur_s=1, juntar_gap_s=1.5):
    """Time intervals (s) in which the frames have a detection.

    `signal` has one score per frame: the best confidence among the valid detections, 0 without any. The detections
    were already filtered by the model `conf`, so any score above 0 counts as a detection. Intervals of up to
    `min_dur_s` are dropped and intervals separated by up to `juntar_gap_s` are merged.
    """
    intervals, start = [], None
    for i, score in enumerate(signal):
        if start is None and score > 0:
            start = i
        elif start is not None and score <= 0:
            intervals.append([start / fps, i / fps])
            start = None
    if start is not None:
        intervals.append([start / fps, len(signal) / fps])

    merged = []
    for a, b in intervals:
        if b - a <= min_dur_s:
            continue
        if merged and a - merged[-1][1] <= juntar_gap_s:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


class ObjectDetection:
    def __init__(self, mode: str, model_name: str = "sam3", model_weights: str | Path | None = None, image_dim: int | None = None, conf: float | None = None, verbose: bool = False):
        """Open-vocabulary detector (SAM2, SAM3, YOLO-World or YOLOE) used by the success and human-intervention metrics.

        Args:
            mode: "image" (with "sam3", "yoloworld" or "yoloe") or "video" (with "sam2", "sam3", "yoloworld" or "yoloe").
            model_name: "sam2", "sam3", "yoloworld" or "yoloe"; picks the predictor and its default model_weights.
            model_weights: Path to the model_weights file. If None, uses the file of `MODEL_WEIGHTS[model]` in `model_weights/`
                inside the package, which is not shipped with the pip install. YOLO-World weights are downloaded
                to this path if missing, as long as the file name is an official one (`yolov8{s,m,l,x}-world.pt`
                or `yolov8{s,m,l,x}-worldv2.pt`); YOLOE (`yoloe-{11,v8,26}*-seg.pt`) weights
                are downloaded the same way. SAM weights must be downloaded manually.
            image_dim: Inference size. If None, uses `MODEL_image_dim[model]`.
            conf: Minimum confidence of a detection. If None, uses 0.5 for "yoloworld" and 0.25 for "yoloe" (in image and video mode alike)
                and, for the SAM models, 0.25 in "image" mode and 0.70 in "video" mode.
        """
        if model_name not in MODEL_WEIGHTS:
            raise ValueError(f"model must be one of {list(MODEL_WEIGHTS)}, got {model_name}")
        if mode not in ("image", "video"):
            raise ValueError(f"mode must be 'image' or 'video', got {mode!r}")
        if mode == "image" and model_name == "sam2":
            raise ValueError("image mode only supports the text-prompted models 'sam3', 'yoloworld' and 'yoloe'")

        if conf is None:
            conf = MODEL_CONF.get(model_name, 0.25 if mode == "image" else 0.70)

        self.mode = mode
        self.model = model_name
        self._classes: list[str] | None = None
        self._save_root = f"eval_results/{model_name}_results/{model_name}_{mode}_detections"
        self.save_dir = self._new_save_dir()

        overrides = {"conf": conf,
                     "quantize": 16,
                     "verbose": verbose, 
                     "save": mode == "video",  # image detections are saved by `_detect_image`, one file per call
                     "imgsz": image_dim or MODEL_image_dim[model_name],
                     "save_dir": str(self.save_dir)}
        
        model_weights = str(model_weights or MODEL_WEIGHTS[model_name])

        if model_name in ("yoloworld", "yoloe"):
            from ultralytics import YOLOE, YOLOWorld

            self.predictor = {"yoloworld": YOLOWorld, "yoloe": YOLOE}[model_name](model_weights)
            self.predict_args = overrides
            return

        overrides = {**overrides, "task": "segment", "mode": "predict", "model": model_weights}
        if mode == "image":
            from ultralytics.models.sam import SAM3SemanticPredictor

            self.predictor = SAM3SemanticPredictor(overrides=overrides)
        elif model_name == "sam2":
            from ultralytics.models.sam import SAM2VideoPredictor

            self.predictor = SAM2VideoPredictor(overrides=overrides)
        else:
            from ultralytics.models.sam import SAM3VideoSemanticPredictor

            self.predictor = SAM3VideoSemanticPredictor(overrides=overrides)


    def _new_save_dir(self) -> Path:
        """Creates this detector's own folder `<root>_<N>`, N being the next free number among its siblings.

        Called once, when the detector is created: every detection of the run is saved inside this folder.
        """
        root = Path(self._save_root)
        root.parent.mkdir(parents=True, exist_ok=True)
        taken = [int(m.group(1)) for d in root.parent.iterdir()
                 if d.is_dir() and (m := re.fullmatch(rf"{re.escape(root.name)}_(\d+)", d.name))]
        save_dir = root.parent / f"{root.name}_{max(taken, default=0) + 1}"
        save_dir.mkdir()
        return save_dir


    @staticmethod
    def _timestamp() -> str:
        """`dd-mm_HH:MM:SS.mmm`; the milliseconds keep two detections in the same second from overwriting each other."""
        now = datetime.now()
        return f"{now:%d-%m_%H:%M:%S}.{now.microsecond // 1000:03d}"


    def _stamp_video(self, video_path: str, stamp: str) -> None:
        """Renames the video Ultralytics just saved (named after the source) to `<timestamp>_<source>`.

        All videos go straight into `self.save_dir`; the timestamp keeps two episodes with the same file name
        (`ep0.mp4` of different sessions) from overwriting each other.
        """
        stem = Path(video_path).stem
        for saved in self.save_dir.glob(f"{stem}.*"):
            if saved.is_file():
                saved.rename(saved.with_name(f"{stamp}_{saved.name}"))


    def run(self, source, prompt: list[str], rois: dict | None = None, **kwargs):
        if self.mode == "image":
            return self._image(source, prompt, rois, **kwargs)
        else: 
            return self._video(source, prompt, **kwargs)


    def _set_classes(self, prompt: list[str]) -> None:
        """Sets the YOLO-World / YOLOE vocabulary, only when it changes (it runs the text encoder)."""
        if self.model == "yoloe" and any(" " in p for p in prompt):
            raise ValueError(f"YOLOE does not accept prompts with spaces, got {prompt}. Use single words (e.g. 'cube').")
        if prompt != self._classes:
            self.predictor.set_classes(prompt)
            self._classes = list(prompt)


    def _detect_image(self, image: np.ndarray, prompt: list[str]):
        if self.model in ("yoloworld", "yoloe"):
            self._set_classes(prompt)
            result = self.predictor.predict(image, **self.predict_args)[0]
        else:
            self.predictor.set_image(image)
            result = self.predictor(text=prompt)[0]
        result.save(filename=str(self.save_dir / f"{self._timestamp()}.jpg"))  # image with the boxes drawn
        return result


    def segment(self, image: np.ndarray, prompt: str, min_area: int = 200, epsilon: float = 0.005) -> tuple[list[list[int]], float] | None:
        """Polygon of the most confident mask of `prompt` in `image`, for the automatic ROIs (`RoiSelector.create_automatic`).

        Needs mode "image" and model "sam3" (its masks come at the size of `image`).

        Args:
            image: BGR image.
            prompt: Text description of the object (e.g. "container").
            min_area: Masks with a smaller area, in pixels of `image`, are ignored.
            epsilon: Tolerance of the polygon simplification, as a fraction of the mask perimeter (higher = fewer vertices).

        Returns:
            `(polygon, confidence)`, the polygon as `[[x, y], ...]` in pixels of `image`, or None if nothing was found.
        """
        if self.mode != "image" or self.model != "sam3":
            raise ValueError(f"segment needs mode='image' and model 'sam3', got {self.mode!r} / {self.model!r}")

        result = self._detect_image(image, [prompt])
        if result.masks is None or result.boxes is None or not len(result.boxes):
            return None

        height, width = image.shape[:2]
        masks = result.masks.data.float().cpu().numpy()
        for i in result.boxes.conf.float().cpu().argsort(descending=True).tolist():
            mask = (masks[i] > 0.5).astype(np.uint8)
            if mask.shape != (height, width):
                mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(contour) < min_area:
                continue
            polygon = cv2.approxPolyDP(contour, epsilon * cv2.arcLength(contour, True), True).reshape(-1, 2)
            if len(polygon) >= 3:
                return polygon.astype(int).tolist(), float(result.boxes.conf[i])
        return None


    def _detect_video(self, video_path: str, prompt: list[str]):
        if self.model in ("yoloworld", "yoloe"):
            self._set_classes(prompt)
            return self.predictor.track(source=video_path, stream=True, **self.predict_args)
        return self.predictor(source=video_path, text=prompt, stream=True)


    def _image(self, image: np.ndarray, prompt, rois, min_area=200, max_area=50_000, iou_thr=0.5):
        polys = {k: np.array(v, np.int32) for k, v in rois.items()}
        counts = {k: 0 for k in polys}
        boxes = self._detect_image(image, prompt).boxes
        if boxes is None or not len(boxes):
            return counts

        xyxy = boxes.xyxy.float().cpu()
        for i in nms(xyxy, boxes.conf.float().cpu(), iou_thr).tolist():
            x1, y1, x2, y2 = xyxy[i].tolist()
            if not min_area < (x2 - x1) * (y2 - y1) < max_area:
                continue
            for name, poly in polys.items():
                if cv2.pointPolygonTest(poly, ((x1 + x2) / 2, y2), False) >= 0:
                    counts[name] += 1
                    break
        return counts


    def _video(self, video_path, prompt, min_area=400):
        video_path = str(video_path)
        capture = cv2.VideoCapture(video_path)
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        capture.release()

        stamp = self._timestamp()
        signal = []
        for r in self._detect_video(video_path, prompt):
            score = 0.0
            if r.boxes is not None and len(r.boxes):
                wh = r.boxes.xywh
                valid = r.boxes.conf[wh[:, 2] * wh[:, 3] > min_area]
                if len(valid):
                    score = float(valid.max())
            signal.append(score)
        self._stamp_video(video_path, stamp)
        return frames_to_intervals(signal, fps)
