from __future__ import annotations

import time
from typing import Any
from typing import Sequence

class CameraStream:
    """Gestiona conexion a camara IP con fallback y reconexion simple."""

    def __init__(
        self,
        camera_url: str,
        fallback_urls: Sequence[str] | None = None,
        open_timeout_seconds: float = 5.0,
        reconnect_interval_seconds: float = 1.5,
        max_retries_per_cycle: int = 2,
    ) -> None:
        self.camera_url = camera_url.strip()
        self.fallback_urls = [url.strip() for url in (fallback_urls or []) if url.strip()]
        self.open_timeout_seconds = max(1.0, open_timeout_seconds)
        self.reconnect_interval_seconds = max(0.2, reconnect_interval_seconds)
        self.max_retries_per_cycle = max(1, max_retries_per_cycle)
        self._capture: Any | None = None
        self._active_url: str = ""

    @property
    def active_url(self) -> str:
        return self._active_url

    def open(self) -> bool:
        """Intenta abrir camara principal y luego fallbacks."""
        if not self._candidate_urls():
            return False

        for _ in range(self.max_retries_per_cycle):
            for url in self._candidate_urls():
                if self._try_open_url(url):
                    return True
            time.sleep(self.reconnect_interval_seconds)
        return False

    def read(self) -> tuple[bool, object]:
        """
        Lee un frame.
        Si falla lectura, intenta reconectar una vez y reintenta lectura.
        """
        if self._capture is None and not self.open():
            return False, None

        if self._capture is None:
            return False, None

        ok, frame = self._capture.read()
        if ok:
            return True, frame

        self._safe_release()
        if not self.open() or self._capture is None:
            return False, None

        return self._capture.read()

    def is_opened(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    def release(self) -> None:
        self._safe_release()

    def _candidate_urls(self) -> list[str]:
        urls = [self.camera_url, *self.fallback_urls]
        deduped: list[str] = []
        for url in urls:
            if url and url not in deduped:
                deduped.append(url)
        return deduped

    def _try_open_url(self, url: str) -> bool:
        cv2 = _load_cv2()
        self._safe_release()
        start = time.time()
        capture = cv2.VideoCapture(url)

        while time.time() - start < self.open_timeout_seconds:
            if capture.isOpened():
                ok, _ = capture.read()
                if ok:
                    self._capture = capture
                    self._active_url = url
                    return True
            time.sleep(0.1)

        capture.release()
        return False

    def _safe_release(self) -> None:
        if self._capture is not None:
            self._capture.release()
        self._capture = None
        self._active_url = ""


def _load_cv2():
    try:
        import cv2
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "OpenCV no esta instalado. Instala dependencias con un Python compatible "
            "(recomendado 3.11 o 3.12) y luego ejecuta: pip install -r requirements.txt"
        ) from exc
    return cv2
