from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile

from alerts.snapshot import SyntheticFrame, UnknownSnapshotAlert
from app import HeadlessRenderer, run_monitoring_loop
from config import CONFIG
from recognition.engine import FaceMatch


class FakeStream:
    def __init__(self, frames: list[SyntheticFrame], active_url: str = "demo://synthetic-camera") -> None:
        self.frames = frames
        self._active_url = active_url
        self._index = 0

    @property
    def active_url(self) -> str:
        return self._active_url

    def open(self) -> bool:
        return True

    def read(self):
        frame = self.frames[min(self._index, len(self.frames) - 1)]
        self._index += 1
        return True, frame

    def release(self) -> None:
        return None


class FakeRecognitionEngine:
    def __init__(self) -> None:
        self._calls = 0

    def recognize_frame(self, frame_bgr):
        self._calls += 1
        if self._calls in (1, 2):
            return [
                FaceMatch(
                    label="Desconocido",
                    confidence=0.18,
                    box=(20, 120, 120, 20),
                    is_known=False,
                    state="unknown",
                )
            ]

        return [
                FaceMatch(
                    label="ana",
                    confidence=0.92,
                    box=(24, 124, 124, 24),
                    is_known=True,
                    state="known",
                )
            ]


def run_smoke_test() -> bool:
    project_root = Path(__file__).resolve().parent
    captures_root = project_root / CONFIG.unknown_captures_dir
    captures_root.mkdir(parents=True, exist_ok=True)

    runtime_config = replace(CONFIG, frame_skip=1, unknown_cooldown_seconds=60)
    stream = FakeStream(
        frames=[
            SyntheticFrame(rgb_color=(48, 48, 48)),
            SyntheticFrame(rgb_color=(64, 64, 64)),
            SyntheticFrame(rgb_color=(80, 80, 80)),
        ]
    )
    engine = FakeRecognitionEngine()
    renderer = HeadlessRenderer()

    with tempfile.TemporaryDirectory(prefix="smoke_", dir=str(captures_root)) as tmp_dir:
        alert = UnknownSnapshotAlert(output_dir=tmp_dir, cooldown_seconds=runtime_config.unknown_cooldown_seconds)
        stats = run_monitoring_loop(
            stream=stream,
            engine=engine,
            alert=alert,
            renderer=renderer,
            config=runtime_config,
            max_frames=3,
        )
        snapshot_files = list(Path(tmp_dir).glob("unknown_*"))

        success = (
            stats.frames_read == 3
            and stats.processed_frames == 3
            and stats.unknown_events == 2
            and stats.snapshots_saved == 1
            and len(snapshot_files) == 1
        )

        print(
            "Smoke test stats: "
            f"frames={stats.frames_read}, "
            f"procesados={stats.processed_frames}, "
            f"desconocidos={stats.unknown_events}, "
            f"snapshots={stats.snapshots_saved}, "
            f"archivos={len(snapshot_files)}"
        )
        if snapshot_files:
            print(f"Snapshot de prueba generado: {snapshot_files[0].name}")

        if success:
            print("Smoke test OK: flujo de monitoreo, cooldown y guardado de evidencia funcionando.")
        else:
            print("Smoke test FAILED: las metricas no coinciden con el comportamiento esperado.")
        return success


if __name__ == "__main__":
    raise SystemExit(0 if run_smoke_test() else 1)
