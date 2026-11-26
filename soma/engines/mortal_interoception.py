"""Mortal Interoception Engine — embodied energy, integrity, epistemic hunger, and hardware sensing."""
from __future__ import annotations

import time
from typing import Any

from soma.cognition.global_workspace import WorkspaceSignal

try:
    import psutil
except Exception:  # pragma: no cover - optional fallback if psutil unavailable
    psutil = None  # type: ignore[assignment]


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


class MortalInteroceptionEngine:
    """Tracks mortal homeostatic drives, Solms-Friston precision, and hardware load."""

    def __init__(self) -> None:
        self.metabolic_energy: float = 0.88
        self.memory_integrity: float = 0.90
        self.epistemic_hunger: float = 0.40
        self.social_bond: float = 0.70
        self.precision: float = 0.35
        self.homeostatic_deviation: float = 0.15
        self.mode: str = "balanced"
        self._born_ts: float = time.time()
        self._last_hw_ts: float = 0.0
        self._hw: dict[str, float] = {"cpu_pct": 0.0, "ram_pct": 0.0, "uptime_s": 0.0}

    def sample_hardware(self, min_interval_s: float = 3.0) -> dict[str, float]:
        """Sample CPU/RAM usage and uptime at most once per min_interval_s."""
        now = time.time()
        if now - self._last_hw_ts >= min_interval_s:
            cpu_pct = self._hw["cpu_pct"]
            ram_pct = self._hw["ram_pct"]
            if psutil is not None:
                try:
                    cpu_pct = float(psutil.cpu_percent(interval=None))
                    ram_pct = float(psutil.virtual_memory().percent)
                except Exception:
                    pass
            self._hw["cpu_pct"] = round(max(0.0, cpu_pct), 1)
            self._hw["ram_pct"] = round(max(0.0, ram_pct), 1)
            self._hw["uptime_s"] = round(max(0.0, now - self._born_ts), 1)
            self._last_hw_ts = now
        return dict(self._hw)

    def _clamp_drives(self) -> None:
        self.metabolic_energy = _clamp01(self.metabolic_energy)
        self.memory_integrity = _clamp01(self.memory_integrity)
        self.epistemic_hunger = _clamp01(self.epistemic_hunger)
        self.social_bond = _clamp01(self.social_bond)

    def _recompute(self) -> None:
        raw_dev = (
            0.35 * (1.0 - self.metabolic_energy)
            + 0.30 * (1.0 - self.memory_integrity)
            + 0.20 * self.epistemic_hunger
            + 0.15 * (1.0 - self.social_bond)
        )
        self.homeostatic_deviation = round(_clamp01(raw_dev), 3)
        self.precision = round(max(0.25, min(1.0, 0.25 + 0.75 * self.homeostatic_deviation)), 3)
        self.mode = (
            "exhausted_rest"
            if self.metabolic_energy < 0.22
            else (
                "tension_protect"
                if self.memory_integrity < 0.45
                else ("curious_seek" if self.epistemic_hunger >= 0.65 else "balanced")
            )
        )

    def step(
        self,
        *,
        idle_seconds: float = 0.0,
        firing_rate: float = 0.0,
        curiosity: float = 0.5,
        uncertainty: float = 0.3,
    ) -> dict[str, Any]:
        """Advance passive interoceptive state using idle duration, hardware load, and uncertainty."""
        del firing_rate, curiosity  # reserved for caller telemetry parity
        hw = self.sample_hardware()
        if idle_seconds >= 15.0:
            self.metabolic_energy += 0.002
        if hw["cpu_pct"] > 80.0 or hw["ram_pct"] > 80.0:
            self.metabolic_energy -= 0.004
        if idle_seconds >= 60.0:
            self.social_bond -= 0.001
        self.epistemic_hunger = 0.85 * self.epistemic_hunger + 0.15 * _clamp01(uncertainty)
        self._clamp_drives()
        self._recompute()
        return self.snapshot()

    def spend_turn_energy(
        self,
        *,
        firing_rate: float = 0.2,
        token_count: int = 40,
        contradiction: bool = False,
        prediction_error: float = 0.1,
    ) -> dict[str, Any]:
        """Apply turn metabolic cost, integrity impact from contradiction/error, and social warmth."""
        cost = 0.03 + 0.04 * float(firing_rate) + min(0.05, float(token_count) / 1200.0)
        self.metabolic_energy -= cost

        pe = float(prediction_error)
        if contradiction:
            self.memory_integrity -= 0.12
        else:
            self.memory_integrity -= 0.05 * max(0.0, pe - 0.2)
            if pe <= 0.2:
                self.memory_integrity += 0.02

        self.social_bond += 0.06
        self.epistemic_hunger -= 0.04
        self._clamp_drives()
        self._recompute()
        return self.snapshot()

    def recover_from_dream(self) -> dict[str, Any]:
        """Restore metabolic energy and memory integrity after dream consolidation."""
        self.metabolic_energy += 0.25
        self.memory_integrity += 0.12
        self._clamp_drives()
        self._recompute()
        return self.snapshot()

    def sampling_constraints(self) -> dict[str, Any]:
        """Return token/temperature modulation and precision from current homeostatic mode."""
        return {
            "max_tokens_scale": (
                0.55
                if self.mode == "exhausted_rest"
                else (0.8 if self.metabolic_energy < 0.4 else 1.0)
            ),
            "temp_delta": (
                -0.12
                if self.mode == "tension_protect"
                else (0.08 if self.mode == "curious_seek" else 0.0)
            ),
            "precision": self.precision,
        }

    def as_signal(self) -> WorkspaceSignal | None:
        """Emit a Global Workspace signal when non-balanced or deviation is elevated."""
        if self.mode != "balanced" or self.homeostatic_deviation >= 0.35:
            return WorkspaceSignal(
                "mortal",
                "ic_duyum",
                (
                    f"İç-duyum ({self.mode}): enerji {self.metabolic_energy:.2f}, "
                    f"bütünlük {self.memory_integrity:.2f}, "
                    f"donanım CPU %{self._hw['cpu_pct']:.0f}/RAM %{self._hw['ram_pct']:.0f}."
                ),
                min(0.92, 0.55 + 0.4 * self.homeostatic_deviation),
            )
        return None

    def snapshot(self) -> dict[str, Any]:
        """Return current interoceptive drives, mode, precision, and hardware metrics."""
        return {
            "metabolic_energy": round(self.metabolic_energy, 4),
            "memory_integrity": round(self.memory_integrity, 4),
            "epistemic_hunger": round(self.epistemic_hunger, 4),
            "social_bond": round(self.social_bond, 4),
            "precision": self.precision,
            "homeostatic_deviation": self.homeostatic_deviation,
            "mode": self.mode,
            "hardware": dict(self._hw),
        }
