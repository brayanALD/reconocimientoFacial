from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from config import AppConfig, CONFIG
from recognition.engine import FaceMatch


class StreamLike(Protocol):
    @property
    def active_url(self) -> str: ...

    def read(self) -> tuple[bool, Any]: ...

    def release(self) -> None: ...


class EngineLike(Protocol):
    def recognize_frame(self, frame_bgr: Any) -> list[FaceMatch]: ...


class AlertLike(Protocol):
    def save_if_allowed(self, frame_bgr: Any) -> Path | None: ...


class RendererLike(Protocol):
    def supports_frame(self, frame: Any) -> bool: ...

    def resize_frame(self, frame: Any, target_width: int) -> Any: ...

    def draw_face_overlay(self, frame: Any, match: FaceMatch) -> None: ...

    def draw_status(self, frame: Any, text: str, color: tuple[int, int, int]) -> None: ...

    def draw_footer(self, frame: Any, text: str) -> None: ...

    def build_info_frame(self, text: str) -> Any: ...

    def show(self, frame: Any) -> bool: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class RunStats:
    frames_read: int = 0
    processed_frames: int = 0
    unknown_events: int = 0
    snapshots_saved: int = 0


def main() -> int:
    args = _parse_args()
    if args.smoke_test:
        from smoke_test import run_smoke_test

        return 0 if run_smoke_test() else 1

    project_root = Path(__file__).resolve().parent
    config = _build_runtime_config(args)
    known_faces_dir = project_root / config.known_faces_dir
    unknown_captures_dir = project_root / config.unknown_captures_dir
    known_faces_dir.mkdir(parents=True, exist_ok=True)
    unknown_captures_dir.mkdir(parents=True, exist_ok=True)

    if not config.camera_url and not config.camera_fallback_urls:
        print("Configura camera_url en config.py o usa --camera-url para iniciar la app.")
        return 1

    from alerts.snapshot import UnknownSnapshotAlert
    from camera.stream import CameraStream
    from recognition.engine import RecognitionEngine

    try:
        engine = RecognitionEngine(
            known_faces_dir=str(known_faces_dir),
            match_tolerance=config.match_tolerance,
            detection_model=config.detection_model,
            detection_upsample_times=config.detection_upsample_times,
            encoding_model=config.encoding_model,
            uncertain_match_margin=config.uncertain_match_margin,
            min_face_size=config.min_face_size,
        )
        loaded = engine.load_known_faces()
    except RuntimeError as exc:
        print(f"No se pudo iniciar el motor de reconocimiento: {exc}")
        return 1

    print(f"Rostros conocidos cargados: {loaded}")
    if loaded == 0:
        print("Aviso: no hay rostros conocidos cargados; todo rostro detectado se tratara como desconocido.")

    stream = CameraStream(
        camera_url=config.camera_url,
        fallback_urls=config.camera_fallback_urls,
        open_timeout_seconds=config.camera_open_timeout_seconds,
        reconnect_interval_seconds=config.camera_reconnect_interval_seconds,
        max_retries_per_cycle=config.camera_max_retries_per_cycle,
    )
    alert = UnknownSnapshotAlert(
        output_dir=str(unknown_captures_dir),
        cooldown_seconds=config.unknown_cooldown_seconds,
    )

    try:
        renderer: RendererLike = (
            HeadlessRenderer()
            if args.headless
            else OpenCvRenderer(config.window_name, config.display_scale)
        )
        if not stream.open():
            print("No fue posible conectar a la camara IP con la URL principal ni con los fallbacks.")
            return 1

        print(f"Camara conectada: {stream.active_url}")
        if not args.headless:
            print("Presiona Q para salir.")

        stats = run_monitoring_loop(
            stream=stream,
            engine=engine,
            alert=alert,
            renderer=renderer,
            config=config,
            max_frames=args.max_frames,
        )
    except RuntimeError as exc:
        print(f"Error de ejecucion: {exc}")
        return 1
    finally:
        stream.release()
        if "renderer" in locals():
            renderer.close()

    print(
        "Resumen: "
        f"frames_leidos={stats.frames_read}, "
        f"frames_procesados={stats.processed_frames}, "
        f"eventos_desconocidos={stats.unknown_events}, "
        f"snapshots_guardados={stats.snapshots_saved}"
    )
    return 0


def run_monitoring_loop(
    stream: StreamLike,
    engine: EngineLike,
    alert: AlertLike,
    renderer: RendererLike,
    config: AppConfig,
    max_frames: int | None = None,
) -> RunStats:
    frame_counter = 0
    processed_frames = 0
    unknown_events = 0
    snapshots_saved = 0
    last_matches: list[FaceMatch] = []

    while True:
        ok, frame = stream.read()
        if not ok or frame is None:
            info_frame = renderer.build_info_frame("Reconectando camara...")
            if renderer.supports_frame(info_frame):
                renderer.draw_status(info_frame, "Reconectando camara...", (0, 0, 255))
                renderer.draw_footer(info_frame, _footer_text(stream.active_url))
            if renderer.show(info_frame):
                break
            continue

        frame_counter += 1
        frame = _resize_frame_for_inference(frame, config.resize_width)

        if _should_process_frame(frame_counter, config.frame_skip):
            last_matches = engine.recognize_frame(frame)
            processed_frames += 1

        match_counts = _count_match_states(last_matches)
        mode_note = _build_mode_note(engine)
        unknown_detected = match_counts["unknown"] > 0
        for match in last_matches:
            if renderer.supports_frame(frame):
                renderer.draw_face_overlay(frame, match)

        if unknown_detected:
            unknown_events += 1
            saved_path = alert.save_if_allowed(frame)
            if saved_path is not None:
                snapshots_saved += 1
                status_text = (
                    f"Snapshot guardado: {saved_path.name}\n"
                    f"{_build_match_summary(match_counts)}\n"
                    f"{mode_note}"
                )
            else:
                status_text = f"{_build_match_summary(match_counts)}\n{mode_note}"
            status_color = _state_color("unknown")
        elif match_counts["uncertain"] > 0:
            status_text = f"{_build_match_summary(match_counts)}\n{mode_note}"
            status_color = _state_color("uncertain")
        elif match_counts["known"] > 0:
            status_text = f"{_build_match_summary(match_counts)}\n{mode_note}"
            status_color = _state_color("known")
        else:
            status_text = f"Sin rostros detectados\n{mode_note}"
            status_color = (180, 180, 180)

        if renderer.supports_frame(frame):
            renderer.draw_status(frame, status_text, status_color)
            renderer.draw_footer(frame, _footer_text(stream.active_url))
        if renderer.show(frame):
            break

        if max_frames is not None and frame_counter >= max_frames:
            break

    return RunStats(
        frames_read=frame_counter,
        processed_frames=processed_frames,
        unknown_events=unknown_events,
        snapshots_saved=snapshots_saved,
    )


class HeadlessRenderer:
    def supports_frame(self, frame: Any) -> bool:
        return False

    def resize_frame(self, frame: Any, target_width: int) -> Any:
        return frame

    def draw_face_overlay(self, frame: Any, match: FaceMatch) -> None:
        return None

    def draw_status(self, frame: Any, text: str, color: tuple[int, int, int]) -> None:
        return None

    def draw_footer(self, frame: Any, text: str) -> None:
        return None

    def build_info_frame(self, text: str) -> None:
        return None

    def show(self, frame: Any) -> bool:
        return False

    def close(self) -> None:
        return None


class OpenCvRenderer:
    def __init__(self, window_name: str, display_scale: float = 1.0) -> None:
        self.window_name = window_name
        self.cv2 = _load_cv2()
        self.display_scale = max(1.0, float(display_scale))
        self.cv2.namedWindow(self.window_name, self.cv2.WINDOW_NORMAL)

    def supports_frame(self, frame: Any) -> bool:
        return frame is not None and hasattr(frame, "shape")

    def resize_frame(self, frame: Any, target_width: int) -> Any:
        if target_width <= 0 or not self.supports_frame(frame):
            return frame

        height, width = frame.shape[:2]
        if width <= target_width:
            return frame

        ratio = target_width / float(width)
        target_height = int(height * ratio)
        return self.cv2.resize(frame, (target_width, target_height), interpolation=self.cv2.INTER_AREA)

    def draw_face_overlay(self, frame: Any, match: FaceMatch) -> None:
        top, right, bottom, left = match.box
        color = _state_color(match.state)
        text = _overlay_text(match)

        self.cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        self.cv2.putText(
            frame,
            text,
            (left, max(20, top - 8)),
            self.cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            self.cv2.LINE_AA,
        )

    def draw_status(self, frame: Any, text: str, color: tuple[int, int, int]) -> None:
        for index, line in enumerate(text.splitlines()):
            self.cv2.putText(
                frame,
                line,
                (12, 24 + (index * 28)),
                self.cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                self.cv2.LINE_AA,
            )

    def draw_footer(self, frame: Any, text: str) -> None:
        height, _ = frame.shape[:2]
        self.cv2.putText(
            frame,
            text,
            (12, max(20, height - 12)),
            self.cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
            self.cv2.LINE_AA,
        )

    def build_info_frame(self, text: str) -> Any:
        frame = self.cv2.UMat(360, 640, self.cv2.CV_8UC3).get()
        frame[:] = (25, 25, 25)
        self.cv2.putText(
            frame,
            text,
            (12, 180),
            self.cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (220, 220, 220),
            2,
            self.cv2.LINE_AA,
        )
        return frame

    def show(self, frame: Any) -> bool:
        if not self.supports_frame(frame):
            return False
        display_frame = frame
        if self.display_scale > 1.0:
            height, width = frame.shape[:2]
            target_size = (
                int(width * self.display_scale),
                int(height * self.display_scale),
            )
            display_frame = self.cv2.resize(
                frame,
                target_size,
                interpolation=self.cv2.INTER_LINEAR,
            )
        self.cv2.imshow(self.window_name, display_frame)
        return bool(self.cv2.waitKey(1) & 0xFF == ord("q"))

    def close(self) -> None:
        self.cv2.destroyAllWindows()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="App local de reconocimiento facial ligero.")
    parser.add_argument("--camera-url", help="Sobrescribe la URL principal de camara para esta ejecucion.")
    parser.add_argument("--headless", action="store_true", help="Ejecuta sin abrir ventana de video.")
    parser.add_argument("--max-frames", type=int, help="Procesa un maximo de frames y luego sale.")
    parser.add_argument("--smoke-test", action="store_true", help="Ejecuta una prueba de humo local sin camara real.")
    return parser.parse_args()


def _build_runtime_config(args: argparse.Namespace) -> AppConfig:
    config = CONFIG
    if args.camera_url:
        config = replace(config, camera_url=args.camera_url)
    return config


def _footer_text(active_url: str) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    source = active_url or "N/A"
    return f"Fuente: {source} | {now}"


def _count_match_states(matches: list[FaceMatch]) -> dict[str, int]:
    counts = {"known": 0, "unknown": 0, "uncertain": 0}
    for match in matches:
        counts[match.state] = counts.get(match.state, 0) + 1
    return counts


def _build_match_summary(match_counts: dict[str, int]) -> str:
    total = sum(match_counts.values())
    if total == 0:
        return "Sin rostros detectados"

    return (
        f"Rostros: {total} | "
        f"Conocidos: {match_counts.get('known', 0)} | "
        f"Dudosos: {match_counts.get('uncertain', 0)} | "
        f"Desconocidos: {match_counts.get('unknown', 0)}"
    )


def _build_mode_note(engine: EngineLike) -> str:
    known_count = getattr(engine, "known_faces_count", 0)
    encoding_available = getattr(engine, "encoding_available", True)

    if known_count == 0:
        return "Modo: deteccion sin base de conocidos"
    if not encoding_available:
        return "Modo: deteccion activa, reconocimiento deshabilitado"
    return "Modo: reconocimiento activo"


def _overlay_text(match: FaceMatch) -> str:
    if match.state == "uncertain":
        return match.label
    return f"{match.label} ({match.confidence:.2f})"


def _state_color(state: str) -> tuple[int, int, int]:
    if state == "known":
        return (0, 200, 0)
    if state == "uncertain":
        return (0, 215, 255)
    return (0, 0, 255)


def _resize_frame_for_inference(frame: Any, target_width: int) -> Any:
    if target_width <= 0 or frame is None or not hasattr(frame, "shape"):
        return frame

    cv2 = _load_cv2()
    height, width = frame.shape[:2]
    if width <= target_width:
        return frame

    ratio = target_width / float(width)
    target_height = int(height * ratio)
    return cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)


def _should_process_frame(frame_counter: int, frame_skip: int) -> bool:
    if frame_counter == 1:
        return True
    return frame_counter % max(1, frame_skip) == 0


def _load_cv2():
    try:
        import cv2
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "OpenCV no esta instalado. Instala dependencias con un Python compatible "
            "(recomendado 3.11 o 3.12) y luego ejecuta: pip install -r requirements.txt"
        ) from exc
    return cv2


if __name__ == "__main__":
    raise SystemExit(main())
