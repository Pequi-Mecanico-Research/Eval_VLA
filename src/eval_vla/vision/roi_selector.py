"""Interactive drawing of polygonal Regions Of Interest (ROIs) on an image.

    python -m eval_vla.vision.roi_selector --image empty_table.png --names table container --out rois.json
    python -m eval_vla.vision.roi_selector --camera 0 --names table container --out rois.json

Controls (OpenCV window):
    left click        add vertex
    right click / z   undo last vertex
    Enter / space     close the current polygon (>= 3 vertices) and go to the next name
    Esc               cancel without saving

`RoiSelector.create_automatic(image, ["container"], "rois.json")` segments the ROIs with SAM3 instead of drawing them.

Besides `rois.json`, `create_rois` saves `rois_preview.png` (filled, outlined and labeled polygons) next to it.
`rois_to_rerun(rois)` logs the polygons over the camera image of the Rerun viewer (`RerunViewer.log_rois`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import os
import cv2

# cv2/config-3.py overwrites QT_QPA_FONTDIR on import, so it must be set after it.
os.environ["QT_QPA_FONTDIR"] = "/usr/share/fonts/truetype/dejavu"
import numpy as np

Rois = dict[str, list[list[int]]]

# fixed colors for the usual names; any other name takes the next color of the palette (hex, same as the graphs)
ROI_NAME_COLORS = {"table": "#1E84F2", "container": "#1FBF9F"}
ROI_PALETTE = ["#1E84F2", "#1FBF9F", "#F28C1E", "#6C71C4", "#BF1F3F", "#859900"]

WINDOW = "ROI selector"
KEY_ENTER, KEY_SPACE, KEY_ESC = (13, 10), 32, 27


def roi_color(name: str, index: int = 0) -> tuple[int, int, int]:
    """RGB color of the ROI `name`; names without a fixed color take `ROI_PALETTE[index]`."""
    hex_color = ROI_NAME_COLORS.get(name, ROI_PALETTE[index % len(ROI_PALETTE)]).lstrip("#")
    return tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))


def _bgr(color_rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    return color_rgb[::-1]


def _label(image: np.ndarray, text: str, anchor: tuple[int, int], color_bgr: tuple[int, int, int]) -> None:
    """Draws `text` on a filled chip of `color_bgr` whose bottom-left corner is near `anchor`, kept inside `image`."""
    scale, thickness, pad = 0.6, 1, 6
    (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x = int(np.clip(anchor[0], 0, max(image.shape[1] - width - 2 * pad, 0)))
    y = int(np.clip(anchor[1] - 4, height + 2 * pad, image.shape[0] - baseline - 1))
    top_left, bottom_right = (x, y - height - 2 * pad), (x + width + 2 * pad, y + baseline)
    cv2.rectangle(image, top_left, bottom_right, color_bgr, -1, cv2.LINE_AA)
    cv2.putText(image, text, (x + pad, y - pad + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def draw_rois(image: np.ndarray, rois: Rois, alpha: float = 0.35, colors: dict[str, tuple[int, int, int]] | None = None) -> np.ndarray:
    """Returns a copy of `image` with each ROI filled (translucent), outlined with its vertices and labeled.

    Args:
        image: BGR image.
        rois: Polygons by name.
        alpha: Opacity of the fill, from 0 (outline only) to 1.
        colors: RGB color by ROI name, to override `roi_color`.
    """
    colors = colors or {}
    rgb = {name: colors.get(name, roi_color(name, i)) for i, name in enumerate(rois)}
    polygons = {name: np.array(points, np.int32) for name, points in rois.items()}

    overlay = image.copy()
    for name, polygon in polygons.items():
        cv2.fillPoly(overlay, [polygon], _bgr(rgb[name]), cv2.LINE_AA)
    out = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)

    for name, polygon in polygons.items():
        color = _bgr(rgb[name])
        cv2.polylines(out, [polygon], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
        for x, y in polygon:
            cv2.circle(out, (int(x), int(y)), 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(out, (int(x), int(y)), 3, color, -1, cv2.LINE_AA)
    for name, polygon in polygons.items():  # labels last, so no outline is drawn over them
        top = polygon[polygon[:, 1].argmin()]
        _label(out, name, (int(polygon[:, 0].min()), int(top[1])), _bgr(rgb[name]))
    return out


def rois_to_rerun(rois: Rois, entity_path: str = "camera/rois") -> None:
    """Logs the polygons to Rerun, static, as labeled outlines in the colors of `draw_rois`.

    `entity_path` must be under the entity of the camera image (`"camera"` in `RerunViewer`) to be drawn over it.
    Needs `rerun-sdk` and an initialized recording (`rr.init`).
    """
    import rerun as rr

    strips = [np.array(points + [points[0]], dtype=np.float32) for points in rois.values()]  # closed loops
    colors = [roi_color(name, i) for i, name in enumerate(rois)]
    rr.log(entity_path, rr.LineStrips2D(strips, colors=colors, labels=list(rois), radii=rr.Radius.ui_points(2.5)), static=True)


class RoiSelector:
    """Collects one polygon per name and creates a GUI to draw it."""

    def __init__(self, image: np.ndarray, names: list[str]) -> None:
        if not names:
            raise ValueError("At least one ROI name is required")
        if len(set(names)) != len(names):
            raise ValueError(f"ROI names must be unique: {names}")
        self.image = image
        self.names = list(names)
        self.rois: Rois = {}
        self.points: list[list[int]] = []
        self.cursor: tuple[int, int] | None = None

    @property
    def current_name(self) -> str | None:
        return self.names[len(self.rois)] if not self.done else None

    @property
    def done(self) -> bool:
        return len(self.rois) == len(self.names)

    def add_point(self, x: int, y: int) -> None:
        if not self.done:
            self.points.append([int(x), int(y)])

    def undo(self) -> None:
        if self.points:
            self.points.pop()

    def close_polygon(self) -> bool:
        """Store the current polygon; returns False if it has fewer than 3 vertices."""
        if self.done or len(self.points) < 3:
            return False
        self.rois[self.current_name] = self.points
        self.points = []
        return True

    def render(self) -> np.ndarray:
        out = draw_rois(self.image, self.rois)
        if self.points:
            color = _bgr(roi_color(self.current_name, len(self.rois)))
            polyline = np.array(self.points + ([list(self.cursor)] if self.cursor else []), np.int32)
            cv2.polylines(out, [polyline], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)
            for p in self.points:
                cv2.circle(out, tuple(p), 6, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(out, tuple(p), 4, color, -1, cv2.LINE_AA)
        status = ("done - press Enter" if self.done
                  else f"drawing '{self.current_name}' ({len(self.points)} pts)  |  click: add  right click/z: undo  Enter: close  Esc: cancel")
        (width, height), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(out, (0, 0), (width + 20, height + 18), (40, 40, 40), -1)
        cv2.putText(out, status, (10, height + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        self.cursor = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.add_point(x, y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.undo()


    @staticmethod
    def load_or_create(rois_path: str | Path, names: list[str], image: np.ndarray | Callable[[], np.ndarray],
                       automatic: bool = True, **automatic_kwargs) -> Rois:
        """Loads `rois_path` if it exists, otherwise creates it: drawn by hand, or with SAM3 if `automatic`
        (`automatic_kwargs` go to `create_automatic`)."""
        
        if Path(rois_path).exists():
            return load_rois(rois_path)
        
        image = image() if callable(image) else image
        if automatic:
            return RoiSelector.create_automatic(image, names, rois_path, **automatic_kwargs)
        return create_rois(image, names, rois_path)


    @staticmethod
    def create_automatic(image: np.ndarray, names: list[str], save_path: str | Path, prompts: dict[str, str] | None = None,
                         model_weights: str | Path | None = None, conf: float = 0.5, epsilon: float = 0.005,
                         preview: bool = True) -> Rois:
        """Creates the ROIs by segmenting each name in the reference `image` with SAM3, and saves them to JSON.

        Each ROI is the polygon of the most confident SAM3 mask of its prompt (e.g. the container on the empty
        table), simplified to a few vertices. Check `rois_preview.png` before using the ROIs.

        Args:
            image: BGR reference image (e.g. the scene before the task).
            names: ROI names; each is also the text prompt of SAM3 unless `prompts` says otherwise.
            save_path: JSON file of the ROIs.
            prompts: Text prompt by ROI name, e.g. `{"container": "plastic box"}`.
            model_weights: SAM3 weights. If None, uses `model_weights/sam3.pt` inside `foundation_models`.
            conf: Minimum confidence of a mask.
            epsilon: Tolerance of the polygon simplification, as a fraction of the mask perimeter.
            preview: Also save `rois_preview.png` (the image with the polygons drawn) next to the JSON.

        Raises:
            RuntimeError: If SAM3 finds no mask for some name; nothing is saved.
        """
        from ..foundation_models.open_vocab_detection import ObjectDetection  # loads torch/ultralytics only when used

        prompts = prompts or {}
        detector = ObjectDetection("image", model_name="sam3", model_weights=model_weights, conf=conf)
        rois: Rois = {}

        for name in names:
            found = detector.segment(image, prompts.get(name, name), epsilon=epsilon)
            if found is None:
                raise RuntimeError(f"SAM3 found no {prompts.get(name, name)!r} for the ROI {name!r}: try another prompt, "
                                   "a lower conf or draw it with create_rois. Nothing saved.")
            rois[name], score = found

        print(f"Saved {list(rois)} to {save_rois(rois, save_path)}")

        if preview:
            preview_path = preview_path_for(save_path)
            cv2.imwrite(str(preview_path), draw_rois(image, rois))

        return rois


    def run(self) -> Rois | None:
        """Open the window and block until all ROIs are drawn (or None on Esc)."""
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW, self._on_mouse)
        try:
            while True:
                cv2.imshow(WINDOW, self.render())
                key = cv2.waitKey(30) & 0xFF
                if key == KEY_ESC:
                    return None
                if key == ord("z"):
                    self.undo()
                elif key in (*KEY_ENTER, KEY_SPACE):
                    if self.done:
                        return self.rois
                    self.close_polygon()
        finally:
            cv2.destroyWindow(WINDOW)


def preview_path_for(rois_path: str | Path) -> Path:
    """Preview image of a ROI JSON, next to it: `rois.json` -> `rois_preview.png`, `rois_ep3.json` -> `rois_preview_ep3.png`."""
    rois_path = Path(rois_path)
    stem = rois_path.stem
    name = "rois_preview" + stem[len("rois"):] if stem.startswith("rois") else f"{stem}_preview"
    return rois_path.with_name(f"{name}.png")


def episode_rois_path(rois_dir: str | Path, episode: int) -> Path:
    """ROIs of one episode inside `rois_dir`: `rois_ep<episode>.json` (the preview goes next to it as
    `rois_preview_ep<episode>.png`). One file per episode, for scenes where the container or camera moves."""
    return Path(rois_dir) / f"rois_ep{episode}.json"


def select_rois(image: np.ndarray, names: list[str]) -> Rois | None:
    """Draw one polygon per name on `image`. Returns None if cancelled."""
    return RoiSelector(image, names).run()


def save_rois(rois: Rois, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rois, indent=2))
    return path


def load_rois(path: str | Path) -> Rois:
    rois = json.loads(Path(path).read_text())
    for name, points in rois.items():
        if len(points) < 3:
            raise ValueError(f"ROI {name!r} in {path} has fewer than 3 vertices")
    return rois


def create_rois(image: np.ndarray, names: list[str], save_path: str | Path, preview: bool = True) -> Rois:
    """Draw one polygon per name on `image` and save them to JSON.

    With `preview`, also saves `rois_preview.png` (the image with the polygons drawn) next to the JSON.
    """
    rois = select_rois(image, names)
    if rois is None:
        raise RuntimeError("ROI drawing cancelled, nothing saved.")
    print(f"Saved {list(rois)} to {save_rois(rois, save_path)}")
    if preview:
        preview_path = preview_path_for(save_path)
        cv2.imwrite(str(preview_path), draw_rois(image, rois))
        print(f"Preview in {preview_path}")
    return rois


def main() -> None:
    from .camera import capture_frame, save_image

    parser = argparse.ArgumentParser(description="Draw polygonal ROIs and save them to JSON.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="image to draw on")
    source.add_argument("--camera", help="camera index/path to capture the image from", default=0)
    parser.add_argument("--names", nargs="+", required=True, help="ROI names, in drawing order")
    parser.add_argument("--out", default="rois.json")
    parser.add_argument("--save-frame", help="with --camera: also save the captured image")
    args = parser.parse_args()

    
    device = int(args.camera) if args.camera.isdigit() else args.camera
    
    image = capture_frame(device)
    
    if args.save_frame:
        save_image(image, args.save_frame)

    rois = select_rois(image, args.names)

    if rois is None:
        print("Cancelled, nothing saved.")
        return
    
    print(f"Saved {list(rois)} to {save_rois(rois, args.out)}")


if __name__ == "__main__":
    main()
