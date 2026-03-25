from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict
import warnings


@dataclass(frozen=True)
class FaceMatch:
    label: str
    confidence: float
    box: tuple[int, int, int, int]  # top, right, bottom, left
    is_known: bool
    state: str = "unknown"


class _MatchResult(TypedDict):
    label: str
    confidence: float
    is_known: bool
    state: str


class RecognitionEngine:
    """Motor local de reconocimiento con embeddings en memoria."""

    def __init__(
        self,
        known_faces_dir: str,
        match_tolerance: float = 0.5,
        detection_model: str = "hog",
        detection_upsample_times: int = 1,
        encoding_model: str = "small",
        uncertain_match_margin: float = 0.08,
        min_face_size: int = 60,
    ) -> None:
        self.known_faces_dir = Path(known_faces_dir)
        self.match_tolerance = match_tolerance
        self.detection_model = detection_model
        self.detection_upsample_times = max(1, detection_upsample_times)
        self.encoding_model = encoding_model
        self.uncertain_match_margin = max(0.0, uncertain_match_margin)
        self.min_face_size = max(20, min_face_size)
        self._known_labels: list[str] = []
        self._known_encodings: list[Any] = []
        self._encoding_available = True
        self._encoding_failure_reason = ""

    @property
    def known_faces_count(self) -> int:
        return len(self._known_labels)

    @property
    def encoding_available(self) -> bool:
        return self._encoding_available

    @property
    def encoding_failure_reason(self) -> str:
        return self._encoding_failure_reason

    def load_known_faces(self) -> int:
        """
        Carga rostros conocidos desde known_faces_dir.
        Convencion recomendada de nombre: persona_1.jpg, ana.png, etc.
        """
        face_recognition, _ = _load_recognition_dependencies()
        self._known_labels.clear()
        self._known_encodings.clear()

        if not self.known_faces_dir.exists():
            return 0

        allowed_ext = {".jpg", ".jpeg", ".png"}
        for image_path in sorted(self.known_faces_dir.iterdir()):
            if image_path.suffix.lower() not in allowed_ext or not image_path.is_file():
                continue

            image = face_recognition.load_image_file(str(image_path))
            encodings = self._extract_encodings(image)
            if not encodings:
                continue

            label = image_path.stem
            self._known_labels.append(label)
            self._known_encodings.append(encodings[0])

        return len(self._known_labels)

    def recognize_frame(self, frame_bgr: Any) -> list[FaceMatch]:
        """
        Detecta y reconoce rostros en el frame (BGR de OpenCV).
        Devuelve una lista con resultados por rostro detectado.
        """
        face_recognition, np = _load_recognition_dependencies()
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        # dlib expects a contiguous uint8 RGB array. The OpenCV channel-reversal view
        # uses negative strides and can break descriptor extraction on live frames.
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        boxes = face_recognition.face_locations(
            rgb,
            number_of_times_to_upsample=self.detection_upsample_times,
            model=self.detection_model,
        )

        if not boxes:
            return []

        if self.known_faces_count == 0:
            return [self._match_without_encoding(box) for box in boxes]

        try:
            encodings = self._extract_encodings(rgb, boxes)
        except TypeError as exc:
            self._disable_encoding(
                "dlib/face_recognition no pudo calcular embeddings en este entorno. "
                "La app seguira en modo deteccion sin reconocimiento."
            )
            return [self._match_without_encoding(box) for box in boxes]

        results: list[FaceMatch] = []
        for box, encoding in zip(boxes, encodings):
            if self._is_uncertain_box(box):
                results.append(
                    FaceMatch(
                        label="Rostro poco claro",
                        confidence=0.0,
                        box=box,
                        is_known=False,
                        state="uncertain",
                    )
                )
                continue

            match = self._match_encoding(encoding)
            results.append(
                FaceMatch(
                    label=match["label"],
                    confidence=match["confidence"],
                    box=box,
                    is_known=match["is_known"],
                    state=match["state"],
                )
            )

        for box in boxes[len(encodings) :]:
            results.append(self._match_without_encoding(box))
        return results

    def _match_encoding(self, unknown_encoding: Any) -> _MatchResult:
        face_recognition, np = _load_recognition_dependencies()
        if not self._known_encodings:
            return {
                "label": "Desconocido",
                "confidence": 0.0,
                "is_known": False,
                "state": "unknown",
            }

        distances = face_recognition.face_distance(self._known_encodings, unknown_encoding)
        best_idx = int(np.argmin(distances))
        best_distance = float(distances[best_idx])
        is_known = best_distance <= self.match_tolerance
        confidence = max(0.0, min(1.0, 1.0 - best_distance))

        if is_known:
            return {
                "label": self._known_labels[best_idx],
                "confidence": confidence,
                "is_known": True,
                "state": "known",
            }

        if best_distance <= self.match_tolerance + self.uncertain_match_margin:
            return {
                "label": "Coincidencia dudosa",
                "confidence": confidence,
                "is_known": False,
                "state": "uncertain",
            }

        return {
            "label": "Desconocido",
            "confidence": confidence,
            "is_known": False,
            "state": "unknown",
        }

    def _is_uncertain_box(self, box: tuple[int, int, int, int]) -> bool:
        top, right, bottom, left = box
        return min(bottom - top, right - left) < self.min_face_size

    def _match_without_encoding(self, box: tuple[int, int, int, int]) -> FaceMatch:
        if self._is_uncertain_box(box):
            return FaceMatch(
                label="Rostro poco claro",
                confidence=0.0,
                box=box,
                is_known=False,
                state="uncertain",
            )

        if self.known_faces_count == 0 or not self._encoding_available:
            return FaceMatch(
                label="Desconocido",
                confidence=0.0,
                box=box,
                is_known=False,
                state="unknown",
            )

        return FaceMatch(
            label="Coincidencia dudosa",
            confidence=0.0,
            box=box,
            is_known=False,
            state="uncertain",
        )

    def _extract_encodings(
        self,
        image_rgb: Any,
        boxes: list[tuple[int, int, int, int]] | None = None,
    ) -> list[Any]:
        api, np = _load_face_recognition_api()
        raw_landmarks = api._raw_face_landmarks(image_rgb, boxes, model=self.encoding_model)
        if not raw_landmarks:
            return []

        # dlib 20 can fail with the single-face call path used by face_recognition.face_encodings.
        # The batch API is compatible with the same landmark objects and avoids that crash.
        detections = api.dlib.full_object_detections()
        for landmark in raw_landmarks:
            detections.append(landmark)

        descriptors = api.face_encoder.compute_face_descriptor(image_rgb, detections, 1)
        return [np.array(descriptor) for descriptor in descriptors]

    def _disable_encoding(self, reason: str) -> None:
        self._encoding_available = False
        if not self._encoding_failure_reason:
            self._encoding_failure_reason = reason


def _load_recognition_dependencies():
    try:
        warnings.filterwarnings(
            "ignore",
            message="pkg_resources is deprecated as an API.*",
            category=UserWarning,
        )
        import face_recognition
        import numpy as np
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Faltan dependencias para reconocimiento facial. "
            "Usa Python 3.11 o 3.12 e instala requirements.txt para habilitar el modo real."
        ) from exc
    return face_recognition, np


def _load_face_recognition_api():
    try:
        warnings.filterwarnings(
            "ignore",
            message="pkg_resources is deprecated as an API.*",
            category=UserWarning,
        )
        import face_recognition.api as api
        import numpy as np
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Faltan dependencias para reconocimiento facial. "
            "Usa Python 3.11 o 3.12 e instala requirements.txt para habilitar el modo real."
        ) from exc
    return api, np
