from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any


def ensure_snapshot_dir(path: str) -> Path:
    snapshot_dir = Path(path)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    return snapshot_dir


@dataclass(frozen=True)
class SyntheticFrame:
    width: int = 640
    height: int = 360
    rgb_color: tuple[int, int, int] = (32, 32, 32)


class UnknownSnapshotAlert:
    """Guarda snapshots de desconocidos con cooldown anti-spam."""

    def __init__(self, output_dir: str, cooldown_seconds: int = 10) -> None:
        self.output_dir = ensure_snapshot_dir(output_dir)
        self.cooldown_seconds = max(1, cooldown_seconds)
        self._last_saved_at: float = 0.0

    def can_save(self) -> bool:
        elapsed = time.time() - self._last_saved_at
        return elapsed >= self.cooldown_seconds

    def save_if_allowed(self, frame_bgr: Any) -> Path | None:
        """
        Guarda snapshot si paso el cooldown.
        Retorna la ruta guardada o None si no guardo.
        """
        if frame_bgr is None or not self.can_save():
            return None

        output_path = self._build_output_path(frame_bgr)
        ok = _write_frame(output_path, frame_bgr)
        if not ok:
            return None

        self._last_saved_at = time.time()
        return output_path

    def _build_output_path(self, frame_bgr: Any) -> Path:
        now = datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = ".jpg" if _can_write_with_opencv(frame_bgr) else ".ppm"
        filename = f"unknown_{now}{suffix}"
        return self.output_dir / filename


def _can_write_with_opencv(frame_bgr: Any) -> bool:
    if not hasattr(frame_bgr, "shape"):
        return False

    try:
        _load_cv2()
    except RuntimeError:
        return False
    return True


def _write_frame(output_path: Path, frame_bgr: Any) -> bool:
    if _can_write_with_opencv(frame_bgr):
        cv2 = _load_cv2()
        return bool(cv2.imwrite(str(output_path), frame_bgr))

    if isinstance(frame_bgr, SyntheticFrame):
        _write_ppm(output_path, frame_bgr)
        return True

    return False


def _write_ppm(output_path: Path, frame: SyntheticFrame) -> None:
    rgb = bytes(frame.rgb_color)
    pixel_count = max(1, frame.width) * max(1, frame.height)
    payload = rgb * pixel_count

    with output_path.open("wb") as handle:
        header = f"P6\n{frame.width} {frame.height}\n255\n".encode("ascii")
        handle.write(header)
        handle.write(payload)


def _load_cv2():
    try:
        import cv2
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "OpenCV no esta instalado. Instala dependencias con un Python compatible "
            "(recomendado 3.11 o 3.12) y luego ejecuta: pip install -r requirements.txt"
        ) from exc
    return cv2
