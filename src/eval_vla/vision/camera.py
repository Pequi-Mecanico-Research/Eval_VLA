"""Frame capture from a camera connected to the computer (USB / V4L2) with OpenCV.

    python -m eval_vla.vision.camera --device 0 --out empty_table.png

`RealSenseEvalCamera` gives the same interface on top of a RealSense that LeRobot already opened (e.g. inside openpi):

    from eval_vla.vision.camera import RealSenseEvalCamera

    camera = RealSenseEvalCamera(robot.cameras["cam_high"]).open()   # after robot.connect()

A camera that was never closed (an exception, Ctrl+C, a forgotten `close()`) is closed when the interpreter exits:
its recording is finalized, so the video is readable, and the device is released.
"""

from __future__ import annotations

import argparse
import atexit
import logging
import threading
import time
import weakref
from pathlib import Path
from typing import Callable

import os
import cv2

# cv2/config-3.py overwrites QT_QPA_FONTDIR on import, so it must be set after it.
os.environ["QT_QPA_FONTDIR"] = "/usr/share/fonts/truetype/dejavu"
import numpy as np

logger = logging.getLogger(__name__)

# cameras opened and not closed yet; `_close_open_cameras` closes the ones left at exit
_OPEN_CAMERAS: weakref.WeakSet[Camera] = weakref.WeakSet()


def _close_open_cameras() -> None:
    """Closes every camera that was never closed: stops its recording (so the video file is finalized) and releases it."""
    for camera in list(_OPEN_CAMERAS):
        try:
            logger.warning("Camera %r was not closed; closing it now", camera.device)
            camera.close()
        except Exception:
            logger.exception("Could not close camera %r", camera.device)


atexit.register(_close_open_cameras)


class Camera:
    """Class that helps with camera implementation to save image."""

    def __init__(self, device: int | str = 0, warmup_frames: int = 10) -> None:
        self.device = device
        self.warmup_frames = warmup_frames
        self._capture: cv2.VideoCapture | None = None
        self._recorder: threading.Thread | None = None
        self._stop_recording = threading.Event()
        self._latest_frame: np.ndarray | None = None
        self._record_error: Exception | None = None
        self._preview_window: str | None = None


    def open(self) -> Camera:
        self._capture = cv2.VideoCapture(self.device)
        if not self._capture.isOpened():
            raise RuntimeError(f"Could not open camera {self.device!r}")
        for _ in range(self.warmup_frames):
            self._capture.read()
        _OPEN_CAMERAS.add(self)
        return self


    def capture(self, save_path: str | Path | None = None, countdown_s: int = 0) -> np.ndarray:
        """Most recent frame (BGR). `countdown_s` waits that many seconds first, printing a countdown."""
        if self._capture is None:
            raise RuntimeError("Camera is not open; call open() or use `with Camera(...)`")

        if self._recorder is not None:
            frame = self._latest_frame
            if frame is None:
                raise RuntimeError("No frame recorded yet")
            if save_path is not None:
                save_image(frame, save_path)
            return frame.copy()

        for remaining in range(countdown_s, 0, -1):
            print(f"Capturing in {remaining}...", flush=True)
            time.sleep(1)

        frame_period = 1 / (self._capture.get(cv2.CAP_PROP_FPS) or 30)

        for _ in range(10):
            start = time.perf_counter()
            self._capture.grab()
            if time.perf_counter() - start > frame_period / 2:
                break

        ok, frame = self._capture.retrieve()

        if not ok:
            raise RuntimeError(f"Could not read a frame from camera {self.device!r}")
        
        if save_path is not None:
            save_image(frame, save_path)

        return frame


    def start_recording(self, save_path: str | Path, preview: bool = True, window_name: str = "Recording") -> Path:
        """Records the camera to a video file in a background thread, optionally showing a live preview window.

        Frames are written on a wall-clock timeline so the video duration matches real time even if the
        camera delivers fewer frames per second than it advertises. The preview is drawn from the main thread
        (Qt cannot show windows from other threads): call `show_preview()` or `wait_for_enter()` while recording.
        Call `stop_recording()` to finish."""
        if self._capture is None:
            raise RuntimeError("Camera is not open; call open() or use `with Camera(...)`")
        if self._recorder is not None:
            raise RuntimeError("Already recording")

        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        fps = self._capture.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(save_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open video writer for {save_path}")

        self._stop_recording.clear()
        self._record_error = None
        self._latest_frame = None
        self._preview_window = window_name if preview else None
        self._recorder = threading.Thread(target=self._record_loop, args=(writer, fps), daemon=True)
        self._recorder.start()
        return save_path


    @property
    def latest_frame(self) -> np.ndarray | None:
        return self._latest_frame


    def show_preview(self, wait_ms: int = 1) -> None:
        if self._preview_window is None or self._latest_frame is None:
            return
        cv2.imshow(self._preview_window, self._latest_frame)
        cv2.waitKey(wait_ms)


    def wait_for_enter(self, prompt: str = "", on_tick: Callable[[], None] | None = None) -> None:
        done = threading.Event()
        threading.Thread(target=lambda: (input(prompt), done.set()), daemon=True).start()
        while not done.is_set():
            if on_tick is not None:
                on_tick()
                done.wait(0.03)
            elif self._preview_window is None:
                done.wait(0.05)
            else:
                self.show_preview(wait_ms=30)


    def stop_recording(self) -> None:
        if self._recorder is None:
            return
        self._stop_recording.set()
        self._recorder.join()
        self._recorder = None
        if self._preview_window is not None:
            cv2.destroyWindow(self._preview_window)
            cv2.waitKey(1)
            self._preview_window = None
        if self._record_error is not None:
            raise RuntimeError("Recording failed") from self._record_error


    def _record_loop(self, writer: cv2.VideoWriter, fps: float) -> None:
        written = 0
        start = time.perf_counter()
        try:
            while not self._stop_recording.is_set():
                ok, frame = self._capture.read()
                if not ok:
                    raise RuntimeError(f"Could not read a frame from camera {self.device!r}")
                self._latest_frame = frame

                due = int((time.perf_counter() - start) * fps) + 1
                for _ in range(max(due - written, 1)):
                    writer.write(frame)
                    written += 1
        except Exception as exc:
            self._record_error = exc
        finally:
            writer.release()


    def close(self) -> None:
        """Stops the recording and releases the device. Safe to call more than once; the device is released
        even if the recording had failed."""
        _OPEN_CAMERAS.discard(self)
        try:
            self.stop_recording()
        finally:
            if self._capture is not None:
                self._capture.release()
                self._capture = None


    def __enter__(self) -> Camera:
        return self.open()


    def __exit__(self, *exc) -> None:
        self.close()


class _RealSenseCapture:
    """Mimics the subset of `cv2.VideoCapture` that `Camera` uses, on top of a RealSense already connected by
    LeRobot. The robot keeps ownership of the device: `release()` is a no-op."""

    def __init__(self, rs_camera, timeout_ms: float = 500) -> None:
        self._cam = rs_camera
        self._timeout_ms = timeout_ms
        self._last: np.ndarray | None = None

    def isOpened(self) -> bool:
        return bool(self._cam.is_connected)

    def read(self) -> tuple[bool, np.ndarray | None]:
        try:
            frame = self._cam.async_read(timeout_ms=self._timeout_ms)
        except Exception:
            logger.exception("Could not read a frame from the RealSense camera")
            return False, None
        # LeRobot returns RGB by default (`ColorMode.RGB`); eval_vla (cv2.imwrite / VideoWriter / segmentation) expects BGR.
        color_mode = getattr(self._cam.config, "color_mode", None)
        if str(getattr(color_mode, "value", color_mode)).lower() == "rgb":
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        return True, frame

    def grab(self) -> bool:
        ok, self._last = self.read()
        return ok

    def retrieve(self) -> tuple[bool, np.ndarray | None]:
        return self._last is not None, self._last

    def get(self, prop: int) -> float:
        value = {
            cv2.CAP_PROP_FPS: self._cam.fps,
            cv2.CAP_PROP_FRAME_WIDTH: self._cam.width,
            cv2.CAP_PROP_FRAME_HEIGHT: self._cam.height,
        }.get(prop)
        return float(value or 0.0)

    def release(self) -> None:
        pass


class RealSenseEvalCamera(Camera):
    """`Camera` (capture, recording, preview) that reads from the robot's RealSense instead of opening a second
    device with OpenCV.

    Args:
        rs_camera: LeRobot's RealSense camera, already connected (`robot.connect()`), e.g. `robot.cameras["cam_high"]`.
            It is not disconnected by `close()`: the robot keeps ownership of the device.
        device: Name used in messages.
        timeout_ms: How long a frame read waits for the camera.
    """

    def __init__(self, rs_camera, device: str = "cam_high", timeout_ms: float = 500) -> None:
        super().__init__(device=device, warmup_frames=0)
        self._rs_camera = rs_camera
        self._timeout_ms = timeout_ms

    def open(self) -> RealSenseEvalCamera:
        self._capture = _RealSenseCapture(self._rs_camera, self._timeout_ms)
        if not self._capture.isOpened():
            self._capture = None
            raise RuntimeError("The robot's RealSense camera is not connected; call robot.connect() first")
        _OPEN_CAMERAS.add(self)
        return self


def save_image(image: np.ndarray, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Could not write image to {path}")
    return path


def load_image(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:  
        raise FileNotFoundError(f"Could not read image {path}")
    return image


def capture_frame(device: int | str = 0, save_path: str | Path | None = None,
                  **camera_kwargs) -> np.ndarray:
    """Open the camera, take one frame and close it."""
    with Camera(device, **camera_kwargs) as cam:
        return cam.capture(save_path)

