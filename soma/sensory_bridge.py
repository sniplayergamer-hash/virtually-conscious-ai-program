"""SensoryBridge — Privacy-aware multimodal sensory & desktop context bridge for SomaMind."""
from __future__ import annotations

import os
import time
from typing import Any

_APP_CATEGORIES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("code", "pycharm", "vscode", "visual studio", "cursor", "terminal", "powershell", "cmd", "git"), "kodlama"),
    (("blender", "unity", "unreal", "maya", "figma", "photoshop"), "3b_tasarim"),
    (("chrome", "edge", "firefox", "brave", "opera"), "tarayici"),
    (("word", "excel", "notion", "obsidian", "pdf", "notepad"), "belge"),
    (("discord", "telegram", "whatsapp", "slack", "teams"), "iletisim"),
    (("spotify", "vlc", "youtube", "music"), "medya"),
)


def classify_window_title(title: str) -> str:
    low = (title or "").strip().lower()
    if not low:
        return ""
    for keys, label in _APP_CATEGORIES:
        if any(k in low for k in keys):
            return label
    return "genel_masaustu"


def get_foreground_window_title() -> str:
    """Safely read active Windows foreground window title without external dependencies."""
    if os.name != "nt":
        return ""
    try:
        import ctypes

        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ""
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        return str(buf.value or "").strip()
    except Exception:
        return ""


class SensoryBridge:
    """Aggregates optional mic energy, camera presence/affect, and desktop activity category with TTL decay."""

    def __init__(self, ttl_seconds: float = 12.0) -> None:
        self.ttl_seconds = float(ttl_seconds)
        self.mic_energy: float = 0.0
        self.speech_rate: float = 0.0
        self.pause_ratio: float = 0.0
        self.voice_pitch: float = 0.0
        self.presence: float | None = None
        self.camera_valence: float = 0.0
        self.camera_arousal: float = 0.0
        self.desktop_category: str = ""
        self.desktop_hint: str = ""
        self.last_signal_ts: float = 0.0
        self.last_desktop_poll_ts: float = 0.0

    def ingest(self, payload: dict[str, Any], privacy_mode: str = "audio_only", desktop_enabled: bool = False) -> dict[str, Any]:
        mode = (privacy_mode or "audio_only").strip().lower()
        if mode == "off":
            return self.status()

        now = time.time()
        if "mic_energy" in payload and payload["mic_energy"] is not None:
            self.mic_energy = round(max(0.0, min(1.0, float(payload["mic_energy"]))), 3)
            self.last_signal_ts = now
        if "speech_rate" in payload and payload["speech_rate"] is not None:
            self.speech_rate = round(max(0.0, min(1.0, float(payload["speech_rate"]))), 3)
            self.last_signal_ts = now
        if "pause_ratio" in payload and payload["pause_ratio"] is not None:
            self.pause_ratio = round(max(0.0, min(1.0, float(payload["pause_ratio"]))), 3)
            self.last_signal_ts = now
        if "voice_pitch" in payload and payload["voice_pitch"] is not None:
            self.voice_pitch = round(max(-1.0, min(1.0, float(payload["voice_pitch"]))), 3)
            self.last_signal_ts = now

        if mode == "full":
            if "presence" in payload and payload["presence"] is not None:
                self.presence = round(max(0.0, min(1.0, float(payload["presence"]))), 3)
                self.last_signal_ts = now
            if "camera_valence" in payload and payload["camera_valence"] is not None:
                self.camera_valence = round(max(-1.0, min(1.0, float(payload["camera_valence"]))), 3)
                self.last_signal_ts = now
            if "camera_arousal" in payload and payload["camera_arousal"] is not None:
                self.camera_arousal = round(max(0.0, min(1.0, float(payload["camera_arousal"]))), 3)
                self.last_signal_ts = now

        if desktop_enabled and isinstance(payload.get("desktop_title"), str) and payload["desktop_title"].strip():
            self.desktop_category = classify_window_title(payload["desktop_title"])
            self.desktop_hint = self.desktop_category
            self.last_signal_ts = now

        return self.status()

    def poll_desktop_if_enabled(self, desktop_enabled: bool, min_interval_s: float = 5.0) -> None:
        if not desktop_enabled:
            self.desktop_category = ""
            self.desktop_hint = ""
            return
        now = time.time()
        if (now - self.last_desktop_poll_ts) < min_interval_s:
            return
        self.last_desktop_poll_ts = now
        title = get_foreground_window_title()
        if title:
            cat = classify_window_title(title)
            if cat:
                self.desktop_category = cat
                self.desktop_hint = cat

    def current_modulation(self) -> dict[str, Any]:
        now = time.time()
        age = now - self.last_signal_ts if self.last_signal_ts > 0 else self.ttl_seconds + 1.0
        fresh = max(0.0, 1.0 - (age / max(1.0, self.ttl_seconds)))

        arousal_boost = round((self.mic_energy * 0.35 + self.speech_rate * 0.25 + self.camera_arousal * 0.30) * fresh, 4)
        valence_bias = round(self.camera_valence * 0.35 * fresh, 4)
        warmth_boost = round(((self.presence or 0.0) * 0.20 + self.mic_energy * 0.10) * fresh, 4)
        return {
            "active": fresh > 0.05 or bool(self.desktop_category),
            "freshness": round(fresh, 3),
            "arousal_boost": arousal_boost,
            "valence_bias": valence_bias,
            "warmth_boost": warmth_boost,
            "desktop_category": self.desktop_category,
        }

    def status(self) -> dict[str, Any]:
        mod = self.current_modulation()
        return {
            "mic_energy": self.mic_energy,
            "speech_rate": self.speech_rate,
            "pause_ratio": self.pause_ratio,
            "voice_pitch": self.voice_pitch,
            "presence": self.presence,
            "camera_valence": self.camera_valence,
            "camera_arousal": self.camera_arousal,
            "desktop_category": self.desktop_category,
            **mod,
        }
