from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from collections import Counter, deque
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
WINDOW_NAME = "Exam Guard"


def _ensure_runtime_packages() -> None:
    required_modules = {
        "cv2": "opencv-python",
        "numpy": "numpy",
    }
    missing_packages: list[str] = []

    for module_name, package_name in required_modules.items():
        try:
            importlib.import_module(module_name)
        except ImportError:
            missing_packages.append(package_name)

    if not missing_packages:
        return

    _install_user_packages(missing_packages)


def _install_user_packages(packages: list[str]) -> None:
    if not packages:
        return

    print(
        "Installing missing runtime packages for the current user: "
        + ", ".join(packages)
    )
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "--user", *packages],
        cwd=str(ROOT),
    )
    raise SystemExit(
        subprocess.call(
            [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
            cwd=str(ROOT),
        )
    )


try:
    _ensure_runtime_packages()
    import cv2
    import numpy as np
except Exception as import_error:  # pragma: no cover - runtime dependency
    cv2 = None
    np = None
    IMPORT_ERROR = import_error
else:
    IMPORT_ERROR = None

@dataclass
class Settings:
    camera_index: int = -1
    width: int = 854
    height: int = 480
    fps: int = 12
    flip_horizontal: bool = True
    show_preview: bool = True
    fullscreen: bool = False
    use_yolo: bool = True
    yolo_model: str = "yolov5n.onnx"
    detection_stride: int = 6
    face_detection_stride: int = 2
    analysis_width: int = 576
    model_input_size: int = 640
    phone_confidence: float = 0.22
    person_confidence: float = 0.28
    output_root: Path = field(default_factory=lambda: ROOT / "sessions")
    record_video: bool = True
    save_snapshots: bool = True
    session_prefix: str = "session"
    gaze_left_threshold: float = 0.40
    gaze_right_threshold: float = 0.60
    head_left_threshold: float = 0.42
    head_right_threshold: float = 0.58
    head_up_threshold: float = 0.40
    head_down_threshold: float = 0.60
    blink_ear_threshold: float = 0.20
    suspicious_movement_threshold: float = 0.014
    sustained_frames_for_gaze_alert: int = 8
    sustained_frames_for_head_alert: int = 8
    sustained_frames_for_phone_alert: int = 2
    sustained_frames_for_multi_face_alert: int = 5
    sustained_frames_for_absence_alert: int = 15
    sustained_frames_for_movement_alert: int = 8
    event_cooldown_seconds: float = 5.0
    medium_risk_threshold: float = 35.0
    high_risk_threshold: float = 65.0
    history_window_seconds: float = 6.0
    timeline_interval_seconds: float = 1.0


@dataclass
class BoundingBox:
    label: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass
class FaceMetrics:
    bbox: tuple[int, int, int, int]
    center: tuple[float, float]
    gaze_ratio: float
    gaze_direction: str
    ear: float
    eyes_closed: bool
    head_horizontal_ratio: float
    head_vertical_ratio: float
    head_direction: str
    movement_score: float
    attention_score: float


@dataclass
class FrameAnalysis:
    frame_index: int
    timestamp: str
    elapsed_seconds: float
    face_count: int
    person_count: int
    phone_detected: bool
    detections: list[BoundingBox] = field(default_factory=list)
    primary_face: FaceMetrics | None = None
    flags: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    risk_score: float = 0.0
    alert_level: str = "clear"
    gaze_away_streak: int = 0
    head_turn_streak: int = 0
    absence_streak: int = 0
    movement_streak: int = 0


@dataclass
class DetectionEvent:
    event_type: str
    severity: str
    message: str
    timestamp: str
    elapsed_seconds: float
    frame_index: int
    risk_score: float
    snapshot_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionSummary:
    session_id: str
    session_dir: str
    started_at: str
    ended_at: str
    duration_seconds: float
    total_frames: int
    total_events: int
    average_risk_score: float
    max_risk_score: float
    event_counts: dict[str, int]
    detector_status: str
    video_path: str | None = None
    report_path: str | None = None


@dataclass
class PreviewControls:
    close_requested: bool = False
    button_rect: tuple[int, int, int, int] = (0, 0, 0, 0)

    def update_button(self, frame_width: int) -> None:
        button_width = 120
        button_height = 38
        margin = 18
        x1 = max(margin, frame_width - button_width - margin)
        y1 = 14
        self.button_rect = (x1, y1, x1 + button_width, y1 + button_height)

    def on_mouse(self, event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        x1, y1, x2, y2 = self.button_rect
        if x1 <= x <= x2 and y1 <= y <= y2:
            self.close_requested = True


def clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return max(minimum, min(maximum, value))


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    if abs(denominator) < 1e-9:
        return default
    return numerator / denominator


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def iso_timestamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


def color_for_alert(level: str) -> tuple[int, int, int]:
    mapping = {
        "clear": (80, 180, 80),
        "low": (80, 180, 80),
        "medium": (0, 200, 255),
        "high": (0, 0, 255),
    }
    return mapping.get(level, (255, 255, 255))


def to_serializable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return to_serializable(asdict(value))
    if isinstance(value, dict):
        return {str(key): to_serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_serializable(item) for item in value]
    return value


# -- FACE ANALYSIS --


class FaceAnalyzer:
    def __init__(self, settings: Settings) -> None:
        if cv2 is None or np is None or IMPORT_ERROR is not None:
            raise RuntimeError(
                "Missing required packages. Activate .venv and run: pip install -r requirements.txt"
            ) from IMPORT_ERROR

        self.settings = settings
        cascade_root = Path(cv2.data.haarcascades)
        self.frontal_face_cascade = cv2.CascadeClassifier(
            str(cascade_root / "haarcascade_frontalface_default.xml")
        )
        self.profile_face_cascade = cv2.CascadeClassifier(
            str(cascade_root / "haarcascade_profileface.xml")
        )
        self.eye_cascade = cv2.CascadeClassifier(str(cascade_root / "haarcascade_eye.xml"))
        self.eye_glasses_cascade = cv2.CascadeClassifier(
            str(cascade_root / "haarcascade_eye_tree_eyeglasses.xml")
        )
        if (
            self.frontal_face_cascade.empty()
            or self.profile_face_cascade.empty()
            or self.eye_cascade.empty()
            or self.eye_glasses_cascade.empty()
        ):
            raise RuntimeError("OpenCV cascade files could not be loaded.")

        self.center_history: deque[tuple[float, float]] = deque(maxlen=12)
        self.reference_center: tuple[float, float] | None = None

    def close(self) -> None:
        return None

    def analyze(self, frame: np.ndarray) -> list[FaceMetrics]:
        working_frame, scale_x, scale_y = self._prepare_frame(frame)
        gray = cv2.cvtColor(working_frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        detected_faces = self._detect_faces(gray)
        if not detected_faces:
            self.center_history.clear()
            return []

        height, width = frame.shape[:2]
        faces: list[FaceMetrics] = []
        for x, y, w, h in detected_faces:
            faces.append(
                self._build_face_metrics(
                    gray,
                    x,
                    y,
                    w,
                    h,
                    width,
                    height,
                    scale_x,
                    scale_y,
                )
            )

        faces.sort(key=self._bbox_area, reverse=True)
        if faces:
            self._update_reference_center(faces[0].center)
            movement_score = self._update_movement(faces[0].center, width, height)
            faces[0].movement_score = movement_score
            faces[0].attention_score = self._attention_score(
                faces[0].gaze_direction,
                faces[0].head_direction,
                faces[0].eyes_closed,
                movement_score,
            )
        return faces

    def _prepare_frame(self, frame: np.ndarray) -> tuple[np.ndarray, float, float]:
        frame_height, frame_width = frame.shape[:2]
        if frame_width <= self.settings.analysis_width:
            return frame, 1.0, 1.0

        scale = self.settings.analysis_width / float(frame_width)
        resized = cv2.resize(
            frame,
            (self.settings.analysis_width, int(frame_height * scale)),
            interpolation=cv2.INTER_LINEAR,
        )
        return resized, 1.0 / scale, 1.0 / scale

    def _build_face_metrics(
        self,
        gray_frame: np.ndarray,
        x: int,
        y: int,
        w: int,
        h: int,
        frame_width: int,
        frame_height: int,
        scale_x: float,
        scale_y: float,
    ) -> FaceMetrics:
        bbox = (
            int(x * scale_x),
            int(y * scale_y),
            int((x + w) * scale_x),
            int((y + h) * scale_y),
        )
        center = (
            float((bbox[0] + bbox[2]) / 2.0),
            float((bbox[1] + bbox[3]) / 2.0),
        )

        roi_gray = gray_frame[y : y + h, x : x + w]
        eyes = self._detect_eyes(roi_gray)

        head_horizontal_ratio, head_vertical_ratio = self._head_pose_ratios(
            center,
            max(1, int(w * scale_x)),
            max(1, int(h * scale_y)),
            frame_width,
            frame_height,
        )
        gaze_ratio = self._estimate_gaze_ratio(roi_gray, eyes)
        gaze_direction = self._classify_gaze(gaze_ratio)
        head_direction = self._classify_head_direction(head_horizontal_ratio, head_vertical_ratio)
        ear = 0.30 if len(eyes) >= 1 else 0.10
        eyes_closed = len(eyes) == 0
        attention_score = self._attention_score(gaze_direction, head_direction, eyes_closed, 0.0)

        return FaceMetrics(
            bbox=bbox,
            center=center,
            gaze_ratio=float(gaze_ratio),
            gaze_direction=gaze_direction,
            ear=float(ear),
            eyes_closed=eyes_closed,
            head_horizontal_ratio=float(head_horizontal_ratio),
            head_vertical_ratio=float(head_vertical_ratio),
            head_direction=head_direction,
            movement_score=0.0,
            attention_score=float(attention_score),
        )

    def _detect_faces(self, gray_frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        frontal_faces = self.frontal_face_cascade.detectMultiScale(
            gray_frame,
            scaleFactor=1.08,
            minNeighbors=5,
            minSize=(72, 72),
        )
        profile_faces = self.profile_face_cascade.detectMultiScale(
            gray_frame,
            scaleFactor=1.08,
            minNeighbors=4,
            minSize=(72, 72),
        )

        flipped = cv2.flip(gray_frame, 1)
        mirrored_profiles = self.profile_face_cascade.detectMultiScale(
            flipped,
            scaleFactor=1.08,
            minNeighbors=4,
            minSize=(72, 72),
        )

        merged = [tuple(map(int, box)) for box in frontal_faces]
        merged.extend(tuple(map(int, box)) for box in profile_faces)

        frame_width = gray_frame.shape[1]
        for px, py, pw, ph in mirrored_profiles:
            original_x = frame_width - px - pw
            merged.append((int(original_x), int(py), int(pw), int(ph)))

        return self._merge_rectangles(merged)

    def _merge_rectangles(
        self, boxes: list[tuple[int, int, int, int]]
    ) -> list[tuple[int, int, int, int]]:
        merged: list[tuple[int, int, int, int]] = []
        for candidate in sorted(boxes, key=lambda item: item[2] * item[3], reverse=True):
            if any(self._iou(candidate, existing) > 0.35 for existing in merged):
                continue
            merged.append(candidate)
        return merged

    def _iou(
        self,
        box_a: tuple[int, int, int, int],
        box_b: tuple[int, int, int, int],
    ) -> float:
        ax1, ay1, aw, ah = box_a
        bx1, by1, bw, bh = box_b
        ax2, ay2 = ax1 + aw, ay1 + ah
        bx2, by2 = bx1 + bw, by1 + bh

        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0

        inter_area = float((ix2 - ix1) * (iy2 - iy1))
        union_area = float((aw * ah) + (bw * bh) - inter_area)
        return safe_div(inter_area, union_area, 0.0)

    def _detect_eyes(self, roi_gray: np.ndarray) -> list[tuple[int, int, int, int]]:
        detections = list(
            self.eye_glasses_cascade.detectMultiScale(
                roi_gray,
                scaleFactor=1.05,
                minNeighbors=4,
                minSize=(18, 18),
            )
        )
        if len(detections) < 2:
            detections.extend(
                list(
                    self.eye_cascade.detectMultiScale(
                        roi_gray,
                        scaleFactor=1.05,
                        minNeighbors=4,
                        minSize=(18, 18),
                    )
                )
            )

        filtered = []
        for ex, ey, ew, eh in detections:
            if ey > roi_gray.shape[0] * 0.65:
                continue
            filtered.append((int(ex), int(ey), int(ew), int(eh)))

        filtered.sort(key=lambda item: item[2] * item[3], reverse=True)
        return sorted(filtered[:2], key=lambda item: item[0])

    def _estimate_gaze_ratio(
        self,
        face_roi_gray: np.ndarray,
        eyes: list[tuple[int, int, int, int]],
    ) -> float:
        if not eyes:
            return 0.5

        ratios: list[float] = []
        for ex, ey, ew, eh in eyes:
            eye_roi = face_roi_gray[ey : ey + eh, ex : ex + ew]
            if eye_roi.size == 0:
                continue

            eye_roi = cv2.GaussianBlur(eye_roi, (5, 5), 0)
            _, thresh = cv2.threshold(
                eye_roi,
                0,
                255,
                cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
            )
            moments = cv2.moments(thresh)
            if moments["m00"] <= 0:
                continue

            pupil_x = moments["m10"] / moments["m00"]
            ratios.append(clamp(pupil_x / max(ew, 1), 0.0, 1.0))

        if not ratios:
            return 0.5
        return float(sum(ratios) / len(ratios))

    def _head_pose_ratios(
        self,
        center: tuple[float, float],
        face_width: int,
        face_height: int,
        frame_width: int,
        frame_height: int,
    ) -> tuple[float, float]:
        if self.reference_center is None:
            baseline_x = frame_width / 2.0
            baseline_y = frame_height / 2.0
        else:
            baseline_x, baseline_y = self.reference_center

        horizontal_delta = safe_div(center[0] - baseline_x, max(face_width, 1), 0.0)
        vertical_delta = safe_div(center[1] - baseline_y, max(face_height, 1), 0.0)
        horizontal_ratio = clamp(0.5 + (horizontal_delta * 0.9), 0.0, 1.0)
        vertical_ratio = clamp(0.5 + (vertical_delta * 0.9), 0.0, 1.0)
        return horizontal_ratio, vertical_ratio

    def _update_reference_center(self, center: tuple[float, float]) -> None:
        if self.reference_center is None:
            self.reference_center = center
            return

        alpha = 0.08
        self.reference_center = (
            ((1.0 - alpha) * self.reference_center[0]) + (alpha * center[0]),
            ((1.0 - alpha) * self.reference_center[1]) + (alpha * center[1]),
        )

    def _classify_gaze(self, ratio: float) -> str:
        if ratio < self.settings.gaze_left_threshold:
            return "left"
        if ratio > self.settings.gaze_right_threshold:
            return "right"
        return "center"

    def _classify_head_direction(self, horizontal_ratio: float, vertical_ratio: float) -> str:
        if horizontal_ratio < self.settings.head_left_threshold:
            return "left"
        if horizontal_ratio > self.settings.head_right_threshold:
            return "right"
        if vertical_ratio < self.settings.head_up_threshold:
            return "up"
        if vertical_ratio > self.settings.head_down_threshold:
            return "down"
        return "center"

    def _attention_score(
        self,
        gaze_direction: str,
        head_direction: str,
        eyes_closed: bool,
        movement_score: float,
    ) -> float:
        score = 1.0
        if gaze_direction != "center":
            score -= 0.35
        if head_direction != "center":
            score -= 0.35
        if eyes_closed:
            score -= 0.10
        if movement_score > self.settings.suspicious_movement_threshold:
            score -= 0.15
        return clamp(score, 0.0, 1.0)

    def _update_movement(self, center: tuple[float, float], width: int, height: int) -> float:
        self.center_history.append(center)
        if len(self.center_history) < 2:
            return 0.0

        frame_diagonal = float(np.hypot(width, height))
        history = list(self.center_history)
        distances = [
            np.hypot(curr[0] - prev[0], curr[1] - prev[1])
            for prev, curr in zip(history, history[1:])
        ]
        average_distance = float(np.mean(distances)) if distances else 0.0
        return average_distance / max(frame_diagonal, 1e-6)

    def _bbox_area(self, face: FaceMetrics) -> int:
        x1, y1, x2, y2 = face.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)


# -- OBJECT DETECTION --


class YoloObjectDetector:
    DEFAULT_MODEL_NAME = "yolov5n.onnx"
    DEFAULT_MODEL_URL = "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.onnx"
    COCO_CLASSES = [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
        "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
        "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
        "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
        "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
        "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
        "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
        "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
        "toothbrush",
    ]

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.enabled = bool(settings.use_yolo)
        self.net = None
        self.model_path = self._resolve_model_path()
        self.input_size = 640
        self.status_message = "disabled by configuration"
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

        if not self.enabled:
            return

        try:
            self._ensure_model_file()
            self.net = cv2.dnn.readNetFromONNX(str(self.model_path))
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self.status_message = f"enabled (OpenCV DNN: {self.model_path.name})"
        except Exception as error:
            self.net = None
            self.status_message = f"people-only fallback ({error})"

    def detect(self, frame) -> list[BoundingBox]:
        if not self.enabled:
            return []

        detections: list[BoundingBox] = []
        if self.net is not None:
            detections.extend(self._detect_with_onnx(frame))

        if self.net is None or not any(box.label == "person" for box in detections):
            detections.extend(self._detect_people_with_hog(frame))

        return self._merge_detections(detections)

    def _resolve_model_path(self) -> Path:
        path = Path(self.settings.yolo_model)
        if path.suffix.lower() != ".onnx":
            return ROOT / self.DEFAULT_MODEL_NAME
        if not path.is_absolute():
            return ROOT / path
        return path

    def _ensure_model_file(self) -> None:
        if self.model_path.exists():
            return
        urllib.request.urlretrieve(self.DEFAULT_MODEL_URL, self.model_path)

    def _detect_with_onnx(self, frame) -> list[BoundingBox]:
        height, width = frame.shape[:2]
        letterboxed, scale, pad_x, pad_y = self._letterbox(frame)
        blob = cv2.dnn.blobFromImage(
            letterboxed,
            scalefactor=1.0 / 255.0,
            size=(self.input_size, self.input_size),
            swapRB=True,
            crop=False,
        )
        self.net.setInput(blob)
        predictions = np.squeeze(self.net.forward())

        if predictions.ndim == 1:
            predictions = np.expand_dims(predictions, axis=0)
        if predictions.ndim == 2 and predictions.shape[0] == len(self.COCO_CLASSES) + 5:
            predictions = predictions.T
        if predictions.ndim == 3:
            predictions = predictions[0]
            if predictions.shape[0] == len(self.COCO_CLASSES) + 5:
                predictions = predictions.T

        boxes: list[list[int]] = []
        scores: list[float] = []
        labels: list[str] = []

        for row in predictions:
            if len(row) < 6:
                continue

            objectness = float(row[4])
            if objectness < 0.10:
                continue

            class_scores = row[5:]
            class_id = int(np.argmax(class_scores))
            label = self.COCO_CLASSES[class_id]
            if label not in {"person", "cell phone"}:
                continue

            confidence = objectness * float(class_scores[class_id])
            threshold = (
                self.settings.phone_confidence
                if label == "cell phone"
                else self.settings.person_confidence
            )
            if confidence < threshold:
                continue

            cx, cy, bw, bh = row[:4]
            x1 = int((cx - (bw / 2.0) - pad_x) / scale)
            y1 = int((cy - (bh / 2.0) - pad_y) / scale)
            x2 = int((cx + (bw / 2.0) - pad_x) / scale)
            y2 = int((cy + (bh / 2.0) - pad_y) / scale)
            x1 = max(0, min(width - 1, x1))
            y1 = max(0, min(height - 1, y1))
            x2 = max(0, min(width, x2))
            y2 = max(0, min(height, y2))
            w_box = max(1, x2 - x1)
            h_box = max(1, y2 - y1)
            boxes.append([x1, y1, w_box, h_box])
            scores.append(confidence)
            labels.append(label)

        detections: list[BoundingBox] = []
        if not boxes:
            return detections

        indexes = cv2.dnn.NMSBoxes(boxes, scores, 0.15, 0.40)
        if len(indexes) == 0:
            return detections

        for index in np.array(indexes).flatten():
            x1, y1, w_box, h_box = boxes[int(index)]
            detections.append(
                BoundingBox(
                    label=labels[int(index)],
                    confidence=float(scores[int(index)]),
                    x1=max(0, x1),
                    y1=max(0, y1),
                    x2=max(0, x1 + w_box),
                    y2=max(0, y1 + h_box),
                )
            )
        return detections

    def _letterbox(self, frame) -> tuple[np.ndarray, float, int, int]:
        height, width = frame.shape[:2]
        scale = min(self.input_size / max(width, 1), self.input_size / max(height, 1))
        new_width = max(1, int(round(width * scale)))
        new_height = max(1, int(round(height * scale)))
        resized = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        pad_x = (self.input_size - new_width) // 2
        pad_y = (self.input_size - new_height) // 2
        canvas[pad_y:pad_y + new_height, pad_x:pad_x + new_width] = resized
        return canvas, scale, pad_x, pad_y

    def _detect_people_with_hog(self, frame) -> list[BoundingBox]:
        if frame.shape[1] > 800:
            scale = 800.0 / float(frame.shape[1])
            resized = cv2.resize(
                frame,
                (800, int(frame.shape[0] * scale)),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            resized = frame
            scale = 1.0

        rects, weights = self.hog.detectMultiScale(
            resized,
            winStride=(10, 10),
            padding=(8, 8),
            scale=1.05,
        )
        detections: list[BoundingBox] = []
        for (x, y, w_box, h_box), weight in zip(rects, weights):
            confidence = float(weight)
            if confidence < 0.55:
                continue
            detections.append(
                BoundingBox(
                    label="person",
                    confidence=confidence,
                    x1=int(x / scale),
                    y1=int(y / scale),
                    x2=int((x + w_box) / scale),
                    y2=int((y + h_box) / scale),
                )
            )
        return detections

    def _merge_detections(self, detections: list[BoundingBox]) -> list[BoundingBox]:
        merged: list[BoundingBox] = []
        for label in ("person", "cell phone"):
            current = [box for box in detections if box.label == label]
            if not current:
                continue

            boxes = [[box.x1, box.y1, max(1, box.x2 - box.x1), max(1, box.y2 - box.y1)] for box in current]
            scores = [box.confidence for box in current]
            indexes = cv2.dnn.NMSBoxes(boxes, scores, 0.15, 0.35)
            if len(indexes) == 0:
                continue
            for index in np.array(indexes).flatten():
                merged.append(current[int(index)])
        return merged


class AsyncObjectDetector:
    def __init__(self, detector: YoloObjectDetector) -> None:
        self.detector = detector
        self.enabled = detector.enabled
        self.status_message = detector.status_message
        self._latest_result: list[BoundingBox] = []
        self._pending_frame = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread = None

        if self.enabled:
            self._thread = threading.Thread(target=self._loop, name="exam-guard-detector", daemon=True)
            self._thread.start()

    def submit(self, frame) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._pending_frame = frame.copy()
        self._wake_event.set()

    def get_latest(self) -> list[BoundingBox]:
        with self._lock:
            return list(self._latest_result)

    def close(self) -> None:
        if self._thread is None:
            return
        self._stop_event.set()
        self._wake_event.set()
        self._thread.join(timeout=1.5)

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.wait(timeout=0.1)
            self._wake_event.clear()

            if self._stop_event.is_set():
                break

            with self._lock:
                frame = self._pending_frame
                self._pending_frame = None

            if frame is None:
                continue

            try:
                result = self.detector.detect(frame)
            except Exception:
                continue

            with self._lock:
                self._latest_result = result


# -- RISK ENGINE --


class RiskEngine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.gaze_streak = 0
        self.head_streak = 0
        self.absence_streak = 0
        self.phone_streak = 0
        self.multi_face_streak = 0
        self.multi_person_streak = 0
        self.movement_streak = 0
        self.recent_scores: deque[float] = deque(
            maxlen=max(1, int(round(settings.history_window_seconds)))
        )
        self.last_event_time: dict[str, float] = {}

    def evaluate(self, analysis: FrameAnalysis) -> tuple[FrameAnalysis, list[DetectionEvent]]:
        self._update_streaks(analysis)

        flags: list[str] = []
        reasons: list[str] = []
        triggered: list[tuple[str, str, str, dict[str, Any]]] = []
        raw_score = 0.0

        if self.phone_streak >= self.settings.sustained_frames_for_phone_alert:
            raw_score += 70.0
            flags.append("phone_detected")
            reasons.append("Cell phone detected near the student.")
            triggered.append(
                ("phone_detected", "high", "Cell phone detected in the exam area.", {"streak": self.phone_streak})
            )

        if self.multi_face_streak >= self.settings.sustained_frames_for_multi_face_alert:
            raw_score += 60.0
            flags.append("multiple_faces")
            reasons.append("More than one face is visible.")
            triggered.append(
                ("multiple_faces", "high", "Multiple faces were detected in the frame.", {"face_count": analysis.face_count})
            )

        if self.multi_person_streak >= self.settings.sustained_frames_for_multi_face_alert:
            raw_score += 55.0
            flags.append("multiple_people")
            reasons.append("Object detector found more than one person.")
            triggered.append(
                ("multiple_people", "high", "Multiple people were detected by the object detector.", {"person_count": analysis.person_count})
            )

        if self.absence_streak >= self.settings.sustained_frames_for_absence_alert:
            raw_score += 40.0
            flags.append("face_absent")
            reasons.append("Student face missing for too long.")
            triggered.append(
                ("face_absent", "medium", "Primary face disappeared for an extended period.", {"streak": self.absence_streak})
            )

        if self.gaze_streak >= self.settings.sustained_frames_for_gaze_alert:
            extra = self.gaze_streak - self.settings.sustained_frames_for_gaze_alert
            raw_score += min(60.0, 35.0 + extra * 2.0)
            flags.append("gaze_away")
            reasons.append("Student keeps looking away from the screen.")
            triggered.append(
                ("gaze_away", "medium", "Sustained gaze away from the screen detected.", {"streak": self.gaze_streak})
            )

        if self.head_streak >= self.settings.sustained_frames_for_head_alert:
            extra = self.head_streak - self.settings.sustained_frames_for_head_alert
            raw_score += min(45.0, 25.0 + extra * 1.5)
            flags.append("head_turned")
            reasons.append("Head pose indicates repeated off-screen attention.")
            triggered.append(
                ("head_turned", "medium", "Head turned away from the center for too long.", {"streak": self.head_streak})
            )

        if self.movement_streak >= self.settings.sustained_frames_for_movement_alert:
            raw_score += 25.0
            flags.append("suspicious_movement")
            reasons.append("Rapid face movement detected.")
            triggered.append(
                ("suspicious_movement", "medium", "Rapid face movement suggests suspicious activity.", {"streak": self.movement_streak})
            )

        if analysis.primary_face and analysis.primary_face.eyes_closed:
            raw_score += 5.0

        self.recent_scores.append(raw_score)
        smoothed_score = sum(self.recent_scores) / len(self.recent_scores)

        analysis.flags = flags
        analysis.reasons = reasons
        analysis.risk_score = round(smoothed_score, 2)
        analysis.alert_level = self._alert_level(smoothed_score)
        analysis.gaze_away_streak = self.gaze_streak
        analysis.head_turn_streak = self.head_streak
        analysis.absence_streak = self.absence_streak
        analysis.movement_streak = self.movement_streak
        return analysis, self._build_events(triggered, analysis)

    def _update_streaks(self, analysis: FrameAnalysis) -> None:
        primary = analysis.primary_face
        self.phone_streak = self.phone_streak + 1 if analysis.phone_detected else 0
        self.multi_face_streak = self.multi_face_streak + 1 if analysis.face_count > 1 else 0
        self.multi_person_streak = self.multi_person_streak + 1 if analysis.person_count > 1 else 0
        self.absence_streak = self.absence_streak + 1 if analysis.face_count == 0 else 0
        self.gaze_streak = self.gaze_streak + 1 if primary and primary.gaze_direction != "center" else 0
        self.head_streak = self.head_streak + 1 if primary and primary.head_direction != "center" else 0
        self.movement_streak = (
            self.movement_streak + 1
            if primary and primary.movement_score > self.settings.suspicious_movement_threshold
            else 0
        )

    def _alert_level(self, score: float) -> str:
        if score >= self.settings.high_risk_threshold:
            return "high"
        if score >= self.settings.medium_risk_threshold:
            return "medium"
        if score > 0:
            return "low"
        return "clear"

    def _build_events(
        self,
        triggered: list[tuple[str, str, str, dict[str, Any]]],
        analysis: FrameAnalysis,
    ) -> list[DetectionEvent]:
        events: list[DetectionEvent] = []
        for event_type, severity, message, metadata in triggered:
            last_seen = self.last_event_time.get(event_type, -1_000_000.0)
            if analysis.elapsed_seconds - last_seen < self.settings.event_cooldown_seconds:
                continue

            self.last_event_time[event_type] = analysis.elapsed_seconds
            events.append(
                DetectionEvent(
                    event_type=event_type,
                    severity=severity,
                    message=message,
                    timestamp=analysis.timestamp,
                    elapsed_seconds=analysis.elapsed_seconds,
                    frame_index=analysis.frame_index,
                    risk_score=analysis.risk_score,
                    metadata=metadata,
                )
            )
        return events


# -- SESSION RECORDING --


class SessionRecorder:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.started_at = iso_timestamp()
        stamp = self.started_at.replace(":", "").replace("-", "")
        self.session_id = f"{settings.session_prefix}_{stamp}"
        self.session_dir = ensure_directory(settings.output_root / self.session_id)
        self.snapshot_dir = ensure_directory(self.session_dir / "snapshots")
        self.video_path = self.session_dir / "session.mp4"
        self.summary_path = self.session_dir / "summary.json"
        self.events_path = self.session_dir / "events.json"
        self.events_csv_path = self.session_dir / "events.csv"
        self.timeline_path = self.session_dir / "timeline.json"
        self.report_path = self.session_dir / "report.md"
        self.writer: cv2.VideoWriter | None = None
        self.video_writer_active = False
        self.events: list[DetectionEvent] = []
        self.timeline: list[dict[str, Any]] = []
        self.total_frames = 0
        self.total_risk = 0.0
        self.max_risk = 0.0
        self.next_timeline_mark = 0.0

    def start(self, frame_width: int, frame_height: int, fps: float) -> None:
        if self.settings.record_video:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(
                str(self.video_path),
                fourcc,
                max(fps, 1.0),
                (frame_width, frame_height),
            )
            self.video_writer_active = self.writer.isOpened()

    def append_analysis(self, analysis: FrameAnalysis) -> None:
        self.total_frames += 1
        self.total_risk += analysis.risk_score
        self.max_risk = max(self.max_risk, analysis.risk_score)

        if analysis.elapsed_seconds + 1e-6 >= self.next_timeline_mark:
            self.timeline.append(
                {
                    "elapsed_seconds": round(analysis.elapsed_seconds, 2),
                    "risk_score": analysis.risk_score,
                    "alert_level": analysis.alert_level,
                    "face_count": analysis.face_count,
                    "person_count": analysis.person_count,
                    "phone_detected": analysis.phone_detected,
                    "flags": list(analysis.flags),
                }
            )
            self.next_timeline_mark += self.settings.timeline_interval_seconds

    def capture_events(self, frame, events: list[DetectionEvent]) -> None:
        for event in events:
            if self.settings.save_snapshots:
                snapshot_path = self.snapshot_dir / f"{event.frame_index:06d}_{event.event_type}.jpg"
                cv2.imwrite(str(snapshot_path), frame)
                event.snapshot_path = str(snapshot_path.resolve())
            self.events.append(event)

    def write_frame(self, frame) -> None:
        if self.writer is not None and self.video_writer_active:
            self.writer.write(frame)

    def finish(self, detector_status: str) -> SessionSummary:
        if self.writer is not None:
            self.writer.release()

        average_risk = self.total_risk / self.total_frames if self.total_frames else 0.0
        event_counts = Counter(event.event_type for event in self.events)
        duration_seconds = round(float(self.timeline[-1]["elapsed_seconds"]), 2) if self.timeline else 0.0

        summary = SessionSummary(
            session_id=self.session_id,
            session_dir=str(self.session_dir.resolve()),
            started_at=self.started_at,
            ended_at=iso_timestamp(),
            duration_seconds=duration_seconds,
            total_frames=self.total_frames,
            total_events=len(self.events),
            average_risk_score=round(average_risk, 2),
            max_risk_score=round(self.max_risk, 2),
            event_counts=dict(event_counts),
            detector_status=detector_status,
            video_path=str(self.video_path.resolve()) if self.video_writer_active else None,
            report_path=str(self.report_path.resolve()),
        )

        self._write_json(self.timeline_path, self.timeline)
        self._write_json(self.events_path, self.events)
        self._write_events_csv()
        self._write_json(self.summary_path, summary)
        return summary

    def rewrite_summary(self, summary: SessionSummary) -> None:
        self._write_json(self.summary_path, summary)

    def _write_json(self, path: Path, payload: Any) -> None:
        path.write_text(json.dumps(to_serializable(payload), indent=2), encoding="utf-8")

    def _write_events_csv(self) -> None:
        with self.events_csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "timestamp",
                    "elapsed_seconds",
                    "frame_index",
                    "event_type",
                    "severity",
                    "message",
                    "risk_score",
                    "snapshot_path",
                ],
            )
            writer.writeheader()
            for event in self.events:
                writer.writerow(
                    {
                        "timestamp": event.timestamp,
                        "elapsed_seconds": f"{event.elapsed_seconds:.2f}",
                        "frame_index": event.frame_index,
                        "event_type": event.event_type,
                        "severity": event.severity,
                        "message": event.message,
                        "risk_score": event.risk_score,
                        "snapshot_path": event.snapshot_path or "",
                    }
                )


# -- REPORTING --


class ReportGenerator:
    def __init__(self, session_dir: Path) -> None:
        self.session_dir = Path(session_dir)
        self.summary_path = self.session_dir / "summary.json"
        self.events_path = self.session_dir / "events.json"
        self.timeline_path = self.session_dir / "timeline.json"
        self.report_path = self.session_dir / "report.md"
        self.report_json_path = self.session_dir / "report.json"

    def generate(self) -> Path:
        summary = self._load_json(self.summary_path, {})
        events = self._load_json(self.events_path, [])
        timeline = self._load_json(self.timeline_path, [])

        top_moments = sorted(
            timeline,
            key=lambda item: float(item.get("risk_score", 0.0)),
            reverse=True,
        )[:5]

        report_payload = {
            "session_id": summary.get("session_id"),
            "total_events": summary.get("total_events", 0),
            "average_risk_score": summary.get("average_risk_score", 0.0),
            "max_risk_score": summary.get("max_risk_score", 0.0),
            "event_counts": summary.get("event_counts", {}),
            "detector_status": summary.get("detector_status", "unknown"),
            "top_risk_moments": top_moments,
        }

        lines = [
            f"# Exam Guard Report - {summary.get('session_id', self.session_dir.name)}",
            "",
            "## Session Summary",
            f"- Started at: {summary.get('started_at', 'n/a')}",
            f"- Ended at: {summary.get('ended_at', 'n/a')}",
            f"- Duration (s): {summary.get('duration_seconds', 0.0)}",
            f"- Total frames: {summary.get('total_frames', 0)}",
            f"- Total events: {summary.get('total_events', 0)}",
            f"- Average risk score: {summary.get('average_risk_score', 0.0)}",
            f"- Maximum risk score: {summary.get('max_risk_score', 0.0)}",
            f"- Detector status: {summary.get('detector_status', 'unknown')}",
            "",
            "## Event Counts",
        ]

        event_counts = summary.get("event_counts", {})
        if event_counts:
            for event_name, count in sorted(event_counts.items()):
                lines.append(f"- {event_name}: {count}")
        else:
            lines.append("- No events detected.")

        lines.extend(["", "## Top Risk Moments"])
        if top_moments:
            for moment in top_moments:
                flags = ", ".join(moment.get("flags", [])) or "none"
                lines.append(
                    f"- t={moment.get('elapsed_seconds', 0.0)}s | risk={moment.get('risk_score', 0.0)} | level={moment.get('alert_level', 'clear')} | flags={flags}"
                )
        else:
            lines.append("- No timeline data available.")

        lines.extend(["", "## Event Log"])
        if events:
            for event in events:
                lines.append(
                    f"- [{event.get('severity', 'n/a').upper()}] {event.get('event_type', 'unknown')} at {event.get('elapsed_seconds', 0.0)}s: {event.get('message', '')}"
                )
        else:
            lines.append("- No event log entries.")

        self.report_path.write_text("\n".join(lines), encoding="utf-8")
        self.report_json_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
        return self.report_path

    def _load_json(self, path: Path, fallback: Any) -> Any:
        if not path.exists():
            return fallback
        return json.loads(path.read_text(encoding="utf-8"))


# -- PIPELINE AND CLI --


def annotate_frame(
    frame,
    faces: list[FaceMetrics],
    detections: list[BoundingBox],
    analysis: FrameAnalysis,
    preview_controls: PreviewControls | None = None,
):
    font = cv2.FONT_HERSHEY_SIMPLEX
    color = color_for_alert(analysis.alert_level)

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 164), (22, 22, 22), -1)
    cv2.putText(
        frame,
        f"Exam Guard | Risk {analysis.risk_score:.1f} | {analysis.alert_level.upper()}",
        (18, 32),
        font,
        0.8,
        color,
        2,
    )
    cv2.putText(
        frame,
        f"Faces: {analysis.face_count}   People: {analysis.person_count}   Phone: {'YES' if analysis.phone_detected else 'NO'}",
        (18, 58),
        font,
        0.62,
        (240, 240, 240),
        2,
    )

    if analysis.primary_face is not None:
        primary = analysis.primary_face
        cv2.putText(
            frame,
            f"Gaze: {primary.gaze_direction} ({primary.gaze_ratio:.2f})   Head: {primary.head_direction} ({primary.head_horizontal_ratio:.2f}/{primary.head_vertical_ratio:.2f})",
            (18, 84),
            font,
            0.55,
            (220, 220, 220),
            1,
        )
        cv2.putText(
            frame,
            f"Movement: {primary.movement_score:.4f}   Attention: {primary.attention_score:.2f}   Streaks G/H/A/M: {analysis.gaze_away_streak}/{analysis.head_turn_streak}/{analysis.absence_streak}/{analysis.movement_streak}",
            (18, 108),
            font,
            0.52,
            (220, 220, 220),
            1,
        )
        cv2.putText(
            frame,
            "Controls: F fullscreen | Q or Esc exit",
            (18, 132),
            font,
            0.5,
            (220, 220, 220),
            1,
        )
    else:
        cv2.putText(
            frame,
            f"No face tracked. Absence streak: {analysis.absence_streak}",
            (18, 84),
            font,
            0.55,
            (220, 220, 220),
            1,
        )
        cv2.putText(
            frame,
            "Controls: F fullscreen | Q or Esc exit",
            (18, 108),
            font,
            0.5,
            (220, 220, 220),
            1,
        )

    if preview_controls is not None:
        preview_controls.update_button(frame.shape[1])
        x1, y1, x2, y2 = preview_controls.button_rect
        cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 40, 200), -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (245, 245, 245), 2)
        cv2.putText(
            frame,
            "Close",
            (x1 + 24, y1 + 26),
            font,
            0.7,
            (255, 255, 255),
            2,
        )

    reasons_y = 156 if analysis.primary_face is not None else 132
    for index, reason in enumerate(analysis.reasons[:2]):
        cv2.putText(frame, reason, (18, reasons_y + index * 24), font, 0.56, color, 2)

    for face in faces:
        x1, y1, x2, y2 = face.bbox
        face_color = color_for_alert(analysis.alert_level)
        cv2.rectangle(frame, (x1, y1), (x2, y2), face_color, 2)
        cv2.putText(
            frame,
            f"Face | gaze={face.gaze_direction} | head={face.head_direction}",
            (x1, max(18, y1 - 8)),
            font,
            0.5,
            face_color,
            2,
        )

    for detection in detections:
        box_color = (0, 0, 255) if detection.label == "cell phone" else (255, 180, 0)
        cv2.rectangle(frame, (detection.x1, detection.y1), (detection.x2, detection.y2), box_color, 2)
        cv2.putText(
            frame,
            f"{detection.label} {detection.confidence:.2f}",
            (detection.x1, max(18, detection.y1 - 8)),
            font,
            0.5,
            box_color,
            2,
        )

    return frame


def open_camera_capture(camera_index: int, settings: Settings):
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    capture = cv2.VideoCapture(camera_index, backend)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, settings.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.height)
    capture.set(cv2.CAP_PROP_FPS, settings.fps)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    return capture


def configure_preview_window(fullscreen: bool, width: int, height: int) -> None:
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    try:
        if fullscreen:
            cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW_NAME, width, height)
    except cv2.error:
        if not fullscreen:
            cv2.resizeWindow(WINDOW_NAME, width, height)


def choose_camera_index(settings: Settings, max_candidates: int = 2) -> int:
    if settings.camera_index >= 0:
        return settings.camera_index

    temp_analyzer = FaceAnalyzer(settings)
    best_face_candidate: tuple[float, int] | None = None
    first_working_camera: int | None = None

    try:
        for camera_index in range(max_candidates):
            capture = open_camera_capture(camera_index, settings)
            if not capture.isOpened():
                capture.release()
                continue

            if first_working_camera is None:
                first_working_camera = camera_index

            frame = None
            for _ in range(4):
                ok, candidate_frame = capture.read()
                if ok:
                    frame = candidate_frame

            capture.release()
            if frame is None:
                continue

            if settings.flip_horizontal:
                frame = cv2.flip(frame, 1)

            faces = temp_analyzer.analyze(frame)
            if not faces:
                continue

            primary_face = max(faces, key=temp_analyzer._bbox_area)
            x1, y1, x2, y2 = primary_face.bbox
            frame_height, frame_width = frame.shape[:2]
            face_area_ratio = ((x2 - x1) * (y2 - y1)) / max(1.0, float(frame_width * frame_height))
            center_x, center_y = primary_face.center
            distance_x = abs(center_x - (frame_width / 2.0)) / max(1.0, frame_width / 2.0)
            distance_y = abs(center_y - (frame_height / 2.0)) / max(1.0, frame_height / 2.0)
            centered_score = 1.0 - min(1.0, (distance_x + distance_y) / 2.0)
            single_face_bonus = 0.10 if len(faces) == 1 else 0.0
            score = (face_area_ratio * 10.0) + (centered_score * 2.0) + single_face_bonus

            if best_face_candidate is None or score > best_face_candidate[0]:
                best_face_candidate = (score, camera_index)
    finally:
        temp_analyzer.close()

    if best_face_candidate is not None:
        return best_face_candidate[1]
    if first_working_camera is not None:
        return first_working_camera
    return 0


def run_monitor(settings: Settings, max_seconds: float | None = None) -> SessionSummary:
    if IMPORT_ERROR is not None:
        raise RuntimeError(
            "Required packages are missing and could not be installed automatically."
        ) from IMPORT_ERROR

    selected_camera_index = choose_camera_index(settings)
    face_analyzer = FaceAnalyzer(settings)
    object_detector = AsyncObjectDetector(YoloObjectDetector(settings))
    risk_engine = RiskEngine(settings)
    recorder = SessionRecorder(settings)

    capture = open_camera_capture(selected_camera_index, settings)

    if not capture.isOpened():
        face_analyzer.close()
        object_detector.close()
        raise RuntimeError("Camera could not be opened. Check webcam permissions or camera index.")

    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or settings.width
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or settings.height
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or float(settings.fps)
    recorder.start(frame_width, frame_height, fps)

    cached_faces: list[FaceMetrics] = []
    cached_detections: list[BoundingBox] = []
    frame_index = 0
    started_at = time.perf_counter()
    preview_controls = PreviewControls()

    if settings.show_preview:
        configure_preview_window(settings.fullscreen, frame_width, frame_height)
        cv2.setMouseCallback(WINDOW_NAME, preview_controls.on_mouse)

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            if settings.flip_horizontal:
                frame = cv2.flip(frame, 1)

            elapsed_seconds = time.perf_counter() - started_at
            if frame_index % settings.face_detection_stride == 0 or not cached_faces:
                cached_faces = face_analyzer.analyze(frame)
            faces = list(cached_faces)

            if object_detector.enabled and frame_index % settings.detection_stride == 0:
                object_detector.submit(frame)
            if object_detector.enabled:
                cached_detections = object_detector.get_latest()

            phone_detected = any(box.label == "cell phone" for box in cached_detections)
            person_count = sum(1 for box in cached_detections if box.label == "person")
            analysis = FrameAnalysis(
                frame_index=frame_index,
                timestamp=iso_timestamp(),
                elapsed_seconds=elapsed_seconds,
                face_count=len(faces),
                person_count=person_count,
                phone_detected=phone_detected,
                detections=list(cached_detections),
                primary_face=faces[0] if faces else None,
            )

            analysis, events = risk_engine.evaluate(analysis)
            annotated = annotate_frame(
                frame.copy(),
                faces,
                cached_detections,
                analysis,
                preview_controls if settings.show_preview else None,
            )
            recorder.append_analysis(analysis)
            if events:
                recorder.capture_events(annotated, events)
            recorder.write_frame(annotated)

            if settings.show_preview:
                cv2.imshow(WINDOW_NAME, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("f"), ord("F")):
                    settings.fullscreen = not settings.fullscreen
                    configure_preview_window(settings.fullscreen, frame_width, frame_height)
                elif key in (ord("q"), 27) or preview_controls.close_requested:
                    break

            frame_index += 1
            if max_seconds is not None and elapsed_seconds >= max_seconds:
                break
    finally:
        capture.release()
        face_analyzer.close()
        object_detector.close()
        if settings.show_preview:
            cv2.destroyAllWindows()

    summary = recorder.finish(object_detector.status_message)
    report_path = ReportGenerator(Path(summary.session_dir)).generate()
    summary.report_path = str(report_path.resolve())
    recorder.rewrite_summary(summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Standalone Exam Guard script. Double-click app.py or run `python app.py`."
    )
    subparsers = parser.add_subparsers(dest="command")

    monitor = subparsers.add_parser("monitor", help="Run live monitoring.")
    monitor.add_argument("--camera-index", type=int, default=-1)
    monitor.add_argument("--width", type=int, default=854)
    monitor.add_argument("--height", type=int, default=480)
    monitor.add_argument("--fps", type=int, default=12)
    monitor.add_argument("--max-seconds", type=float, default=None)
    monitor.add_argument("--no-preview", action="store_true")
    monitor.add_argument("--fullscreen", action="store_true")
    monitor.add_argument("--no-yolo", action="store_true")
    monitor.add_argument("--no-record", action="store_true")
    monitor.add_argument("--no-snapshots", action="store_true")
    monitor.add_argument("--no-flip", action="store_true")
    monitor.add_argument("--output-root", type=str, default=str(ROOT / "sessions"))
    monitor.add_argument("--session-prefix", type=str, default="session")
    monitor.add_argument("--yolo-model", type=str, default="yolov5n.onnx")
    monitor.add_argument("--detection-stride", type=int, default=6)
    monitor.add_argument("--face-detection-stride", type=int, default=2)
    monitor.add_argument("--analysis-width", type=int, default=576)
    monitor.add_argument("--model-input-size", type=int, default=640)

    report = subparsers.add_parser("report", help="Regenerate a report for a saved session.")
    report.add_argument("--session-dir", type=str, default=None)
    report.add_argument("--output-root", type=str, default=str(ROOT / "sessions"))
    return parser


def resolve_settings(args: argparse.Namespace) -> Settings:
    return Settings(
        camera_index=args.camera_index,
        width=args.width,
        height=args.height,
        fps=args.fps,
        flip_horizontal=not args.no_flip,
        show_preview=not args.no_preview,
        fullscreen=args.fullscreen,
        use_yolo=not args.no_yolo,
        yolo_model=args.yolo_model,
        detection_stride=max(1, args.detection_stride),
        face_detection_stride=max(1, args.face_detection_stride),
        analysis_width=max(320, args.analysis_width),
        model_input_size=max(320, args.model_input_size),
        output_root=Path(args.output_root),
        record_video=not args.no_record,
        save_snapshots=not args.no_snapshots,
        session_prefix=args.session_prefix,
    )


def resolve_session_dir(output_root: Path, requested_dir: str | None) -> Path:
    if requested_dir:
        session_dir = Path(requested_dir)
        if not session_dir.exists():
            raise FileNotFoundError(f"Session directory does not exist: {session_dir}")
        return session_dir

    if not output_root.exists():
        raise FileNotFoundError(f"Sessions folder does not exist: {output_root}")

    candidates = [path for path in output_root.iterdir() if path.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No sessions found under {output_root}")
    return max(candidates, key=lambda item: item.stat().st_mtime)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in {"monitor", "report"}:
        argv = ["monitor", *argv]

    args = build_parser().parse_args(argv)
    if args.command == "monitor":
        summary = run_monitor(resolve_settings(args), max_seconds=args.max_seconds)
        print(json.dumps(to_serializable(summary), indent=2))
        return 0

    session_dir = resolve_session_dir(Path(args.output_root), args.session_dir)
    report_path = ReportGenerator(session_dir).generate()
    print(f"Report written to {report_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped by user.")
        raise SystemExit(1)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        try:
            input("Press Enter to close...")
        except EOFError:
            pass
        raise SystemExit(1)
