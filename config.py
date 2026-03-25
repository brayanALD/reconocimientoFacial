from dataclasses import dataclass, field


@dataclass(frozen=True)
class AppConfig:
    camera_url: str = "http://192.168.1.2:8082/video"
    camera_fallback_urls: tuple[str, ...] = field(default_factory=tuple)
    camera_open_timeout_seconds: float = 4.0
    camera_reconnect_interval_seconds: float = 1.5
    camera_max_retries_per_cycle: int = 2
    known_faces_dir: str = "data/known_faces"
    unknown_captures_dir: str = "data/unknown_captures"
    frame_skip: int = 4
    resize_width: int = 640
    match_tolerance: float = 0.6
    unknown_cooldown_seconds: int = 12
    detection_model: str = "hog"
    detection_upsample_times: int = 2
    encoding_model: str = "small"
    uncertain_match_margin: float = 0.08
    min_face_size: int = 60
    display_scale: float = 2.0
    window_name: str = "ReconocimientoFacial"


CONFIG = AppConfig()
