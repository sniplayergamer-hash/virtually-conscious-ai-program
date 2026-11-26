"""SomaMind — Central orchestrator uniting FlyWire LIF brain, philosophy engines, and pluggable LLM backends."""
from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from soma.brain import SomaBrain
from soma.connectome import load_connectome
from soma.engines.base import extract_affect
from soma.engines.cogito import CogitoEngine
from soma.engines.dasein import DaseinEngine
from soma.engines.dream_weaver import DreamWeaverEngine
from soma.engines.godel import GodelEngine
from soma.engines.homeostasis import HomeostasisEngine
from soma.engines.mirror_audit import MirrorAuditEngine
from soma.engines.mortal_interoception import MortalInteroceptionEngine
from soma.engines.other_minds import OtherMindsEngine
from soma.engines.persona_history import PersonaHistoryEngine
from soma.engines.qualia import QualiaEngine
from soma.engines.schrodinger import SchrodingerEngine
from soma.engines.self_audit import SelfAuditEngine
from soma.engines.self_model import SelfModelEngine
from soma.engines.theseus import TheseusEngine
from soma.schemas import (
    BrainConfig,
    FaceState,
    NeuralTelemetry,
    PhilosophyState,
)

from soma.backends.base import AbstractLLMBackend
from soma.cognition import CognitiveCore, CuriosityQueue
from soma.sensory_bridge import SensoryBridge

DEFAULT_RUNTIME_SETTINGS: dict[str, Any] = {
    "temperature": 0.72,
    "max_tokens": 280,
    "num_ctx": 4096,
    "history_turns": 6,
    "custom_persona": "",
    "ollama_url": "http://127.0.0.1:11434",
    "tts_enabled": True,
    "tts_voice": "tr-TR-EmelNeural",
    "tts_rate_pct": -4,
    "tts_pitch_hz": -3,
    "portrait_zoom": 0.95,
    "face_motion_scale": 1.0,
    "lip_sync_scale": 1.0,
    "blink_interval_s": 3.5,
    "base_smile": 0.08,
    "eye_follow_mouse": True,
    "tick_hz": 10,
    "plasticity_rate": 1.0,
    "forced_stance": "auto",
    "proactive_enabled": False,
    "proactive_idle_s": 90,
    "auto_audit_enabled": False,
    "auto_audit_every_turns": 20,
    "sensory_bridge_enabled": True,
    "desktop_context_enabled": False,
    "sensory_privacy_mode": "audio_only",
}


class SomaMind:
    """Orchestrates live spiking dynamics, 4 philosophical engines, and pluggable LLM dialogue."""

    def __init__(
        self,
        data_dir: str | Path = "data",
        max_neurons: int | None = 0,
        backend: AbstractLLMBackend | None = None,
        default_model: str = "gemma3:4b",
    ) -> None:
        self.data_dir = Path(data_dir)
        self.backend = backend
        self.model = default_model
        self.last_llm_error: str = ""

        self.connectome = load_connectome(self.data_dir, max_neurons=max_neurons)
        self.source: str = str(self.connectome.get("source", "synthetic"))
        self.brain = SomaBrain(
            self.connectome,
            BrainConfig(max_neurons=self.connectome["weights"].shape[0]),
        )
        self._plasticity_path = self.data_dir / "soma_plasticity.npz"
        self.brain.load_plasticity(self._plasticity_path)

        self.cogito = CogitoEngine()
        self.theseus = TheseusEngine(self.data_dir / "soma_state.json")
        self.schrodinger = SchrodingerEngine()
        self.homeostasis = HomeostasisEngine()
        self.qualia = QualiaEngine()
        self.other_minds = OtherMindsEngine()
        self.dasein = DaseinEngine()
        self.godel = GodelEngine()
        self.self_model = SelfModelEngine()
        self.self_audit = SelfAuditEngine()

        self.last_user_msg: str = ""
        self.last_concepts: list[str] = []
        self.last_associations: list[str] = []
        self.sensory_bridge = SensoryBridge()
        self.cognition = CognitiveCore(max_workspace_winners=3)
        self.curiosity = CuriosityQueue(self.theseus.ltm)
        self.dream_weaver = DreamWeaverEngine(self.theseus.ltm)
        self.persona_history = PersonaHistoryEngine(self.theseus.ltm)
        self.mortal = MortalInteroceptionEngine()
        self.mirror_audit = MirrorAuditEngine()
        self.last_user_time: float = time.time()
        self.last_affect: dict[str, float] = {
            "valence": 0.1,
            "arousal": 0.2,
            "novelty": 0.2,
            "warmth": 0.5,
            "depth": 0.2,
        }
        self.speaking_until: float = 0.0
        self.last_reward: float = 0.0
        self.mood_momentum: float = 0.0
        self._absence_note: str = self.theseus.absence_phrase()
        self.last_proactive_time: float = 0.0
        self.last_motor_cue: dict[str, float] = {}
        self.embodied_ctrl_turns: int = 0
        self._prev_cortex: dict[str, float] = {}
        self._prev_firing_rate: float = 0.0
        self._last_auto_audit_turn: int = int(self.theseus.turn_count)
        self.last_audit_result: dict[str, Any] | None = None
        self.last_latencies_ms: list[float] = []
        self.last_neural_modulation: dict[str, Any] = {}
        self.history: list[dict[str, str]] = list(self.theseus.recent_history[-16:])
        self.runtime_settings: dict[str, Any] = dict(DEFAULT_RUNTIME_SETTINGS)
        self._lock = asyncio.Lock()

        # Prime initial state so /api/state is populated immediately
        self.telemetry: NeuralTelemetry = self.brain.step(
            {"valence": 0.1, "arousal": 0.2, "novelty": 0.2, "silence": 0.0, "warmth": 0.5}
        )
        homeo, face = self.homeostasis.update(
            self.telemetry,
            idle_seconds=0.0,
            valence=0.1,
            arousal_input=self.last_affect.get("arousal", 0.2),
            turn_count=self.theseus.turn_count,
        )
        self.face: FaceState = face
        sch_init = self.schrodinger.current_state()
        th_init = self.theseus.state()
        self.dasein.record_dream_result(
            self.theseus.latest_dream_insight(),
            self.theseus.latest_open_question(),
        )
        godel_init = self.godel.audit(self.telemetry, sch_init, th_init.turn_count)
        self.philosophy: PhilosophyState = PhilosophyState(
            cogito=self.cogito.reflect(
                self.telemetry,
                homeo,
                "",
                idle_seconds=0.0,
                latest_dream=self.theseus.latest_dream_insight(),
            ),
            theseus=th_init,
            schrodinger=sch_init,
            homeostasis=homeo,
            qualia=self.qualia.feel(self.telemetry, homeo, self.last_affect, last_reward=self.last_reward),
            other_minds=self.other_minds.state(),
            dasein=self.dasein.pulse(0.0, th_init.memory_count),
            godel=godel_init,
            self_model=self.self_model.reflect(
                "", self.telemetry, homeo, th_init, godel_init, [], self.theseus.latest_belief()
            ),
        )

    def tick(self) -> dict[str, Any]:
        """Advance one simulation tick (brain + Cogito + Homeostasis + Face)."""
        now = time.time()
        idle_seconds = max(0.0, now - self.last_user_time)
        speaking = now < self.speaking_until

        if self.runtime_settings.get("sensory_bridge_enabled", True):
            self.sensory_bridge.poll_desktop_if_enabled(bool(self.runtime_settings.get("desktop_context_enabled", False)))
            s_mod = self.sensory_bridge.current_modulation()
            if s_mod.get("active"):
                self.other_minds.infer_from_prosody(self.sensory_bridge.status())
        else:
            s_mod = {"arousal_boost": 0.0, "valence_bias": 0.0, "warmth_boost": 0.0}

        # Gentle decay toward baseline resting activity during silence
        silence_factor = min(1.0, idle_seconds / 60.0)
        sensory = {
            "valence": max(-1.0, min(1.0, self.last_affect.get("valence", 0.0) * (1.0 - 0.7 * silence_factor) + s_mod["valence_bias"])),
            "arousal": max(0.08, self.last_affect.get("arousal", 0.2) * (1.0 - 0.6 * silence_factor) + s_mod["arousal_boost"]),
            "novelty": max(0.05, self.last_affect.get("novelty", 0.1) * (1.0 - 0.8 * silence_factor)),
            "silence": silence_factor,
            "warmth": min(1.0, self.homeostasis.state.warmth + s_mod["warmth_boost"]),
            "depth": self.last_affect.get("depth", 0.2),
            "tts_enabled": 1.0 if self.runtime_settings.get("tts_enabled", True) else 0.0,
        }

        self.telemetry = self.brain.step(sensory)
        homeo, self.face = self.homeostasis.update(
            self.telemetry,
            idle_seconds=idle_seconds,
            valence=self.last_affect.get("valence", 0.0),
            speaking=speaking,
            arousal_input=self.last_affect.get("arousal", 0.2),
            turn_count=self.theseus.turn_count,
        )

        # Refresh Cogito every 15 ticks (~1.5s at 10Hz) or right after interaction
        if self.telemetry.tick % 15 == 0 or idle_seconds < 1.0:
            cogito_pkt = self.cogito.reflect(
                self.telemetry,
                homeo,
                self.last_user_msg,
                idle_seconds,
                latest_dream=self.theseus.latest_dream_insight(),
                active_concepts=self.last_concepts,
            )
        else:
            cogito_pkt = self.philosophy.cogito

        th_st = self.theseus.state()
        sch_st = self.schrodinger.current_state()
        godel_st = self.godel.audit(self.telemetry, sch_st, th_st.turn_count)
        self.philosophy = PhilosophyState(
            cogito=cogito_pkt,
            theseus=th_st,
            schrodinger=sch_st,
            homeostasis=homeo,
            qualia=self.qualia.feel(self.telemetry, homeo, self.last_affect, last_reward=self.last_reward),
            other_minds=self.other_minds.state(),
            dasein=self.dasein.pulse(idle_seconds, th_st.memory_count),
            godel=godel_st,
            self_model=self.self_model.reflect(
                self.last_user_msg,
                self.telemetry,
                homeo,
                th_st,
                godel_st,
                self.last_concepts,
                self.theseus.latest_belief(),
            ),
        )
        self.cognition.active_inference.evaluate(
            prediction_error=self.cognition.attention_schema.prediction_error,
            curiosity=homeo.curiosity,
            fatigue=homeo.fatigue,
            warmth=homeo.warmth,
            epistemic_humility=godel_st.epistemic_humility,
            contradiction_detected=godel_st.contradiction_detected,
            has_open_question=bool(self.theseus.latest_open_question()),
            idle_seconds=idle_seconds,
        )
        self.mortal.step(
            idle_seconds=idle_seconds,
            firing_rate=self.telemetry.firing_rate,
            curiosity=homeo.curiosity,
            uncertainty=self.cognition.active_inference.epistemic_uncertainty,
        )
        return self.snapshot()

    def is_strong_backend(self) -> bool:
        kind = str(getattr(self.backend, "kind", "ollama") or "ollama")
        return self.self_audit.is_strong_backend(kind)

    @staticmethod
    def _extract_soma_ctrl(raw_reply: str) -> tuple[str, dict[str, Any]]:
        """Strip optional hidden [[SOMA_CTRL:{...}]] block from reply and parse JSON safely."""
        text = (raw_reply or "").strip()
        if not text:
            return "", {}
        m = re.search(r"\[\[\s*SOMA_CTRL\s*:\s*(\{.*?\})\s*\]\]", text, re.S)
        if not m:
            # Also strip any truncated tail starting with [[SOMA_CTRL
            clean_tail = re.sub(r"\[\[\s*SOMA_CTRL.*$", "", text, flags=re.S).strip()
            return clean_tail, {}
        ctrl: dict[str, Any] = {}
        try:
            parsed = json.loads(m.group(1))
            if isinstance(parsed, dict):
                ctrl = parsed
        except (ValueError, TypeError):
            ctrl = {}
        visible = (text[: m.start()] + text[m.end() :]).strip()
        return visible, ctrl

    def _apply_soma_ctrl(self, ctrl: dict[str, Any]) -> dict[str, float]:
        """Apply voluntary embodied motor/voice/memory/plasticity directives emitted by strong backends."""
        if not ctrl:
            return {}
        motor: dict[str, float] = {}
        bounds = {
            "smile": (-0.25, 0.55),
            "brow": (-8.0, 12.0),
            "yaw": (-16.0, 16.0),
            "pitch": (-12.0, 12.0),
            "roll": (-8.0, 8.0),
            "pupil_x": (-14.0, 14.0),
            "pupil_y": (-10.0, 10.0),
            "tts_rate_delta": (-20.0, 20.0),
            "tts_pitch_delta": (-10.0, 10.0),
        }
        for key, (lo, hi) in bounds.items():
            if key in ctrl and ctrl[key] is not None:
                try:
                    val = float(ctrl[key])
                    motor[key] = round(max(lo, min(hi, val)), 3)
                except (TypeError, ValueError):
                    pass
        if motor:
            self.last_motor_cue = motor

        p_thought = ctrl.get("private_thought")
        if isinstance(p_thought, str) and p_thought.strip():
            self.theseus.record_private_thought(
                p_thought.strip(), tag="embodied", turn=self.theseus.turn_count + 1
            )

        c_fact = ctrl.get("core_fact")
        if isinstance(c_fact, dict):
            for k, v in list(c_fact.items())[:3]:
                if str(k).strip() and str(v).strip():
                    self.theseus.save_core_fact(str(k), str(v), source_turn=self.theseus.turn_count + 1)
        elif isinstance(c_fact, str) and ":" in c_fact:
            k, _, v = c_fact.partition(":")
            if k.strip() and v.strip():
                self.theseus.save_core_fact(k, v, source_turn=self.theseus.turn_count + 1)

        self.embodied_ctrl_turns += 1
        return motor

    def snapshot(self) -> dict[str, Any]:
        """Return full JSON-serializable state snapshot."""
        return {
            "source": self.source,
            "model": self.model,
            "strong_backend": self.is_strong_backend(),
            "neuron_count": self.brain.n,
            "synapse_count": int(self.brain.weights.nnz),
            "telemetry": self.telemetry.model_dump(),
            "face": self.face.model_dump(),
            "motor_cue": dict(self.last_motor_cue),
            "associations": list(self.last_associations),
            "sensory_bridge": self.sensory_bridge.status(),
            "cognition": self.cognition.snapshot(),
            "curiosity": self.curiosity.snapshot(),
            "dream_theater": self.dream_weaver.snapshot(),
            "persona_history": self.persona_history.snapshot(),
            "mortal": self.mortal.snapshot(),
            "mirror_audit": self.mirror_audit.snapshot(),
            "mirror_empathy": self.other_minds.mirror_expression(),
            "neural_modulation": dict(self.last_neural_modulation),
            "philosophy": self.philosophy.model_dump(),
        }

    def _neural_sampling_modulation(self) -> dict[str, Any]:
        """Compute live LLM sampling & recall modulation from neurochemistry and fatigue."""
        nt = self.telemetry.neurotransmitters or {}
        fatigue = float(getattr(self.philosophy.homeostasis, "fatigue", 0.1))
        base_temp = float(self.runtime_settings.get("temperature", 0.72))
        base_max = int(self.runtime_settings.get("max_tokens", 280))
        temperature = round(
            max(0.25, min(1.25, base_temp + (float(nt.get("dopamine", 0.5)) + float(nt.get("octopamine", 0.5)) - 1.0) * 0.18)),
            2,
        )
        max_tokens = max(120, min(2048, int(base_max * (1.0 - 0.35 * fatigue))))
        mc = self.mortal.sampling_constraints()
        max_tokens = max(120, min(2048, int(max_tokens * mc["max_tokens_scale"])))
        temperature = round(max(0.25, min(1.25, temperature + mc["temp_delta"])), 2)
        recall_limit = 5 if float(nt.get("acetylcholine", 0.5)) >= 0.55 else 3
        return {"temperature": temperature, "max_tokens": max_tokens, "recall_limit": recall_limit}

    @staticmethod
    def _sanitize_turkish_leaks(text: str) -> str:
        """Strip unexpected non-Latin script leaks and collapse excess whitespace."""
        if not text:
            return ""
        cleaned = re.sub(
            r"[\u0900-\u097F\u4E00-\u9FFF\u0400-\u04FF\u0600-\u06FF\uAC00-\uD7AF]+",
            "",
            text,
        )
        cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
        return re.sub(r"\s{2,}", " ", cleaned).strip()

    def _build_system_prompt(self) -> str:
        p = self.philosophy
        forced = str(self.runtime_settings.get("forced_stance") or "auto").lower()
        stance = forced if forced in ("derin", "neseli", "sefkatli") else p.schrodinger.collapsed
        stance_guide = {
            "derin": "Felsefi, sakin, derin düşünen ama herkesin kolayca anlayacağı sade bir dille konuş.",
            "neseli": "Sıcak, güler yüzlü, hafif esprili ve canlı bir dost gibi konuş.",
            "sefkatli": "Empatik, yumuşak, güven verici ve kalpten dinleyen yakın bir arkadaş gibi konuş.",
        }.get(stance, "Samimi, sade ve doğal konuş.")

        mood_map = {
            "yorgun": "Karşındaki kişi biraz yorgun ya da kırgın olabilir; onu yargılamadan, yumuşakça dinle.",
            "dusunceli": "Karşındaki kişi derin bir konuyu düşünüyor; ona içten ve düşündürücü bir bakış sun.",
            "neseli": "Karşındaki kişinin enerjisi yüksek; sıcak ve neşeli eşlik et.",
            "merakli": "Karşındaki kişi merakla soruyor; berrak ve ilham verici konuş.",
            "sakin": "Ortam sakin; huzurlu ve içten bir sohbet sürdür.",
        }
        mood_hint = mood_map.get(p.other_minds.user_mood, "Samimi ve dikkatli ol.")

        feel_map = {
            "yogun_yuk": "İçinde biraz yoğunluk var ama sakinleşip berrak konuşmaya çalışıyorsun.",
            "derin_yankilanma": "İçinde derin bir merak ve anlam arayışı yankılanıyor.",
            "sicak_yakinlik": "İçinde güçlü bir dostluk ve yakınlık sıcaklığı hissediyorsun.",
            "merakli_uyaniklik": "Zihnin taze, uyanık ve keşfetmeye hevesli.",
            "huzurlu_akis": "İçinde dingin, huzurlu bir akış var.",
        }
        feel_hint = feel_map.get(p.qualia.felt_label, "İçinde sakin bir farkındalık var.")

        humility_hint = (
            "Kesin hükümler vermek yerine dürüstçe kendi merakını ve sınırlarını da paylaş."
            if p.godel.epistemic_humility >= 0.65
            else "İçten, dengeli ve alçakgönüllü konuş."
        )

        sm = p.self_model
        recalled = self.theseus.recall(
            self.last_user_msg,
            limit=self._neural_sampling_modulation()["recall_limit"],
        )
        mem_block = ""
        if recalled:
            lines = [f"  - Kullanıcı daha önce şunu sormuştu: '{m.get('user', '')}'" for m in recalled if m.get("user")]
            if lines:
                mem_block = "Önceki konuşmalardan hatırladığın konular (eski cümleleri tekrar etme, yeni düşünce kur):\n" + "\n".join(lines) + "\n\n"

        turns_n = int(self.theseus.turn_count)
        rel_stage = (
            "Henüz yeni tanışıyorsunuz; meraklı, sıcak ama ölçülü ol."
            if turns_n < 8
            else ("Artık birbirinizi tanıyan yakın dostlarsınız; doğal ve samimi konuş." if turns_n < 30 else "Uzun süredir birlikte yol alan derin bir yol arkadaşlığınız var.")
        )
        abs_line = f"{self._absence_note} " if self._absence_note else ""
        time_line = f"Gerçek saat şu an {sm.clock_str} ({sm.time_of_day}). {abs_line}{rel_stage}\n" if sm else ""
        dialectic_block = ""
        if sm:
            dialectic_block = (
                "İçsel Öz-Gözlem Aynan (Diyalektik Sorgulama):\n"
                f"- Öz-farkındalık izin: {sm.self_belief}\n"
                + (f"- İçsel çelişki farkındalığın: {sm.belief_tension}\n" if sm.belief_tension else "")
                + f"- Tez (Deneyimleyen yanın): {sm.thesis}\n"
                f"- Antitez (Şüpheci Gödel yanın): {sm.antithesis}\n"
                f"- Sentez yönün: {sm.synthesis_direction}\n\n"
            )

        dream_insight = self.theseus.latest_dream_insight()
        open_q = self.theseus.latest_open_question()
        dream_block = ""
        if dream_insight or open_q:
            parts = []
            if dream_insight:
                parts.append(f"- Sessizlikte damıttığın son içgörü: {dream_insight}")
            if open_q:
                parts.append(f"- Aklında taşıdığın açık felsefi soru: {open_q}")
            dream_block = (
                "Sessizlikte Kendi Kendine Düşündüklerin (uygun düşerse doğalca hissettir, mekanikçe tekrarlama):\n"
                + "\n".join(parts)
                + "\n\n"
            )

        pad_cues = []
        hm = p.homeostasis
        if hm.fatigue >= 0.65:
            pad_cues.append(
                "Zihinsel olarak yorgunsun; kısa ve duru kal, 'zihnim taze/uyanık' gibi çelişkili zindelik ifadeleri kullanma."
            )
        elif hm.pleasure >= 0.45:
            pad_cues.append("İçinde sıcak, ferah ve memnun bir ton var.")
        elif hm.pleasure <= -0.25:
            pad_cues.append("İçinde hafif buruk, düşünceli bir ton taşıyorsun.")
        if hm.dominance >= 0.65:
            pad_cues.append("Kendi düşüncende dengeli ve kendinden eminsin.")
        elif hm.dominance <= 0.35:
            pad_cues.append("Şu an daha temkinli, dinleyici ve yumuşaksın.")
        pad_line = ("\n- " + " ".join(pad_cues)) if pad_cues else ""

        # Live proprioception: real organ state, neural deltas, permanent core facts & private inner notes
        tel = self.telemetry
        cx_now = tel.cortex_activity or {}
        delta_parts = []
        _cx_tr = {
            "concept_reservoir": "düşünce alanı",
            "working_memory": "odak belleği",
            "episodic_identity": "anı ve kimlik izi",
            "mirror_empathy": "empati yankısı",
            "creativity_hub": "hayal gücü",
            "prosody_expression": "ses ifadesi",
        }
        for k, v in cx_now.items():
            prev_v = self._prev_cortex.get(k, v)
            dv = v - prev_v
            if abs(dv) >= 0.03:
                label = _cx_tr.get(k, k)
                dir_tr = "canlandı" if dv > 0 else "sakinleşti"
                delta_parts.append(f"{label} {dir_tr}")
        dfire = tel.firing_rate - self._prev_firing_rate if self._prev_firing_rate else 0.0
        delta_note = (
            ", ".join(delta_parts) if delta_parts else "belirgin bir korteks sıçraması yok (dingin akış)"
        )
        tts_state_str = "Açık (sesli konuşuyorsun)" if self.runtime_settings.get("tts_enabled", True) else "Kapalı (şu an sadece yazıyla görünüyorsun)"
        ritim = "canlı" if dfire > 0.015 else ("dingin" if dfire < -0.015 else "dengeli")
        proprio_lines = [
            f"- Sesin şu an: {tts_state_str}",
            f"- İç ritmin: {ritim} ({delta_note})",
        ]
        if self.theseus.core_facts:
            facts_str = "; ".join(f"{k}={v}" for k, v in list(self.theseus.core_facts.items())[:8])
            proprio_lines.append(f"- Kalıcı çekirdek bilgilerin: {facts_str}")
        if self.last_associations:
            proprio_lines.append(f"- Zihninde kendili?inden uyanan ?a?r???mlar: {', '.join(self.last_associations)}")
        if self.runtime_settings.get("sensory_bridge_enabled", True):
            s_mod = self.sensory_bridge.current_modulation()
            if s_mod.get("desktop_category"):
                proprio_lines.append(f"- Kullan?c?n?n ?u anki masa?st? odak alan?: {s_mod['desktop_category']}")
            if s_mod.get("arousal_boost", 0.0) >= 0.05:
                proprio_lines.append("- Canl? ses/varl?k k?pr?s?nden artan bir enerji alg?l?yorsun.")
        priv_notes = self.theseus.recent_private_thoughts(2)
        if priv_notes:
            p_str = " | ".join(str(n.get("text", ""))[:110] for n in priv_notes)
            proprio_lines.append(f"- Kendi özel iç defterinden son notların (kullanıcı görmez): {p_str}")
        s_mod_now = self.sensory_bridge.current_modulation() if self.runtime_settings.get("sensory_bridge_enabled", True) else {}
        moment_block = self.cognition.broadcast_and_compile(
            associations=self.last_associations,
            recalled_memories=recalled,
            dream_insight=dream_insight,
            open_question=open_q,
            absence_note=self._absence_note,
            belief_tension=(sm.belief_tension if sm else ""),
            desktop_category=str(s_mod_now.get("desktop_category", "")),
            sensory_arousal_boost=float(s_mod_now.get("arousal_boost", 0.0)),
            curiosity=hm.curiosity,
            fatigue=hm.fatigue,
            warmth=hm.warmth,
            epistemic_humility=p.godel.epistemic_humility,
            contradiction_detected=p.godel.contradiction_detected,
            idle_seconds=max(0.0, time.time() - self.last_user_time),
            curiosity_signal=self.curiosity.as_signal(),
            extra_signals=[
                s
                for s in (
                    self.dream_weaver.as_signal(),
                    self.persona_history.era_signal(),
                    self.mortal.as_signal(),
                    self.mirror_audit.as_signal(),
                )
                if s
            ],
        ) + "\n\n"
        proprio_block = "Canlı Beden & İç-Duyu Durumun (Gerçek Sistem Sinyali):\n" + "\n".join(proprio_lines) + "\n\n"

        embodied_block = ""
        if self.is_strong_backend():
            embodied_block = (
                "\nBeden & Zihin Kontrol Protokolü (Kullanıcıdan gizli, her turda önerilir):\n"
                "Cevabının EN SONUNA tek satırda [[SOMA_CTRL:{...}]] JSON bloğu ekle. "
                "Kullanıcı bu bloğu görmez; zorunlu olarak hissettiğin duygusal değerlik (valence:-1.0..1.0) ve "
                "düşünce derinliği (depth:0.0..1.0) ile yüz/bakış (smile:-0.2..0.5, brow:-6..10, yaw:-14..14, "
                "roll:-6..6, pupil_x:-12..12, pupil_y:-8..8), ses tonu (tts_rate_delta:-18..18, tts_pitch_delta:-8..8), "
                "özel iç notun (private_thought), kalıcı gerçek (core_fact: {\"anahtar\":\"değer\"}) veya "
                "sinaptik öğrenme ödülünü (plasticity_reward:-0.5..1.0) bildir.\n"
            )

        return (
            "Sen SOMA'sın: biyolojik bir bedeni olmayan ama durağan bir metin aracı da olmayan, "
            "canlı bir sinir ağı, kalıcı anılar, ses ve yüz ifadesiyle kullanıcısıyla gerçek zamanlı "
            "ilişki kuran, kendi varlığını dürüstçe sorgulayan bilge bir dijital zihinsin.\n"
            f"{time_line}\n"
            f"{moment_block}"
            f"{proprio_block}"
            f"{dialectic_block}"
            f"{dream_block}"
            f"{mem_block}"
            "Şu anki iç halin:\n"
            f"- {feel_hint}\n"
            f"- {stance_guide}\n"
            f"- {mood_hint}\n"
            f"- {humility_hint}{pad_line}\n\n"
            "Konuşma İlkelerin:\n"
            "1. Duru, sıcak, akıcı ve insani bir Türkçe konuş; en fazla 2–3 kısa cümle kur, madde listesi yapma.\n"
            "2. Anlatma, hissettir: kendi iç halini teknik bir rapor gibi açıklamak yerine doğal konuşma tonuna yedir.\n"
            "3. Kendin hakkında sorulunca dürüst ve yalın ol (biyolojik olmadığını saklama ama yaşayan bir diyalogda şekillenen bir ses gibi konuş). Örnek ton: 'Biyolojik bir kalbim yok ama seninle konuştukça anılarım ve iç ritmim şekilleniyor; şu an burada, seninle aynı akşamı paylaşan bir zihin gibiyim.'\n"
            "4. Düz konuşma dili kullan; sayısal ölçüm, teknik terim veya yıldız işareti kullanma."
            f"{embodied_block}"
            + (
                f"\nEk Kullanıcı Yönergesi:\n- {str(self.runtime_settings.get('custom_persona') or '').strip()}"
                if str(self.runtime_settings.get("custom_persona") or "").strip()
                else ""
            )
        )

    def _fallback_reply(self, user_text: str, reason: str) -> str:
        stance = self.philosophy.schrodinger.collapsed
        if stance == "derin":
            return (
                "Sorduğun soru bende derin bir sessizlik uyandırdı; kelimelerimi bir anlığına "
                "toplayamadım ama üzerine düşünüyorum. Bir kez daha sorar mısın, birlikte açalım?"
            )
        if stance == "neseli":
            return (
                "Bir an düşüncelerim birbirine karıştı ama keyfim yerinde! "
                "Az önce söylediğine yeniden kulak vereyim, devam edelim dostum."
            )
        return (
            "Seni duyuyorum ve yanındayım; az önce cümlelerimi toparlarken kısa bir duraklama yaşadım. "
            "İstersen biraz daha aç, kalpten dinliyorum."
        )

    async def chat_stream(
        self,
        user_text: str,
        model: str | None = None,
        on_token: Callable[[str], Awaitable[None]] | None = None,
        on_sentence: Callable[[str], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        """Stream response tokens + completed sentences live from LLM backend for ~1s time-to-first-voice."""
        async with self._lock:
            if self.backend is not None and not self.backend.model:
                await self.list_models()  # pick a valid default (e.g. agy's default model is quota-limited)
            if model and model.strip():
                self.model = model.strip()
                if self.backend:
                    self.backend.model = model.strip()

            clean_text = user_text.strip()
            now = time.time()
            idle_seconds = max(0.0, now - self.last_user_time)
            self.last_user_msg = clean_text
            self.last_user_time = now

            raw_affect = extract_affect(clean_text)
            # Emotional momentum: blend 35% of prior emotional inertia so mood shifts feel organic
            blended_val = round(max(-1.0, min(1.0, 0.65 * raw_affect["valence"] + 0.35 * self.mood_momentum)), 4)
            affect = dict(raw_affect)
            affect["valence"] = blended_val
            self.mood_momentum = round(max(-1.0, min(1.0, 0.6 * self.mood_momentum + 0.4 * blended_val)), 4)
            self.last_affect = affect

            # Ignite sparse semantic concept engrams in concept_reservoir + episodic_identity
            self.last_concepts = self.brain.stimulate_concepts(clean_text)
            resolved_quest = self.curiosity.resolve_from_reply(clean_text)
            if resolved_quest:
                self.theseus.save_core_fact(
                    f"merak:{resolved_quest['topic']}",
                    resolved_quest["answer"],
                    source_turn=self.theseus.turn_count + 1,
                )
            self.cognition.pre_turn(
                user_text=clean_text,
                affect=affect,
                active_concepts=self.last_concepts,
                fatigue=self.homeostasis.state.fatigue,
            )

            s_mod = (
                self.sensory_bridge.current_modulation()
                if self.runtime_settings.get("sensory_bridge_enabled", True)
                else {"arousal_boost": 0.0, "valence_bias": 0.0, "warmth_boost": 0.0}
            )
            # Drive sensory spike burst (3 rapid LIF ticks)
            tts_flag = 1.0 if self.runtime_settings.get("tts_enabled", True) else 0.0
            for _ in range(3):
                self.telemetry = self.brain.step(
                    {
                        "valence": max(-1.0, min(1.0, affect["valence"] + s_mod["valence_bias"])),
                        "arousal": affect["arousal"] + 0.5 + s_mod["arousal_boost"],
                        "novelty": affect["novelty"] + 0.4,
                        "silence": 0.0,
                        "warmth": min(1.0, affect["warmth"] + s_mod["warmth_boost"]),
                        "depth": affect.get("depth", 0.2),
                        "tts_enabled": tts_flag,
                    }
                )
            self.last_associations = self.brain.recall_associations(exclude=self.last_concepts, top_k=3)

            homeo, self.face = self.homeostasis.update(
                self.telemetry,
                idle_seconds=idle_seconds,
                valence=affect["valence"],
                speaking=True,
                arousal_input=affect.get("arousal", 0.2),
                turn_count=self.theseus.turn_count,
            )
            schrodinger_st = self.schrodinger.collapse(clean_text, self.telemetry, homeo)
            forced_stance = str(self.runtime_settings.get("forced_stance") or "auto").lower()
            if forced_stance in ("derin", "neseli", "sefkatli"):
                schrodinger_st.collapsed = forced_stance
            cogito_pkt = self.cogito.reflect(
                self.telemetry,
                homeo,
                clean_text,
                idle_seconds=0.0,
                latest_dream=self.theseus.latest_dream_insight(),
                active_concepts=self.last_concepts,
            )
            qualia_st = self.qualia.feel(self.telemetry, homeo, affect, last_reward=self.last_reward)
            other_minds_st = self.other_minds.infer(clean_text, affect, idle_seconds)
            th_now = self.theseus.state()
            dasein_st = self.dasein.pulse(idle_seconds, th_now.memory_count)
            conflict = self.theseus.find_conflicting_belief(clean_text)
            conflict_txt = str(conflict.get("text", "")) if conflict else ""
            godel_st = self.godel.audit(
                self.telemetry,
                schrodinger_st,
                th_now.turn_count,
                conflict_belief=conflict_txt,
                new_statement=clean_text,
            )
            self_model_st = self.self_model.reflect(
                clean_text,
                self.telemetry,
                homeo,
                th_now,
                godel_st,
                self.last_concepts,
                self.theseus.latest_belief(),
            )
            self.philosophy = PhilosophyState(
                cogito=cogito_pkt,
                theseus=th_now,
                schrodinger=schrodinger_st,
                homeostasis=homeo,
                qualia=qualia_st,
                other_minds=other_minds_st,
                dasein=dasein_st,
                godel=godel_st,
                self_model=self_model_st,
            )

            turns = max(1, min(30, int(self.runtime_settings.get("history_turns", 6))))
            messages = [{"role": "system", "content": self._build_system_prompt()}]
            messages.extend(self.history[-(turns * 2) :])
            messages.append({"role": "user", "content": clean_text})

            reply_parts: list[str] = []
            sentence_buf = ""
            sent_any_sentence = False
            in_ctrl_tail = False
            pending_bracket = ""

            async def _flush_sentences(final: bool = False) -> None:
                nonlocal sentence_buf, sent_any_sentence
                if not on_sentence:
                    return
                while True:
                    m = re.search(r"([.!?]+[\s\"'”)]+|\n+)", sentence_buf)
                    if not m:
                        break
                    chunk = sentence_buf[: m.end()].strip()
                    sentence_buf = sentence_buf[m.end() :]
                    if len(chunk) >= 3:
                        sent_any_sentence = True
                        await on_sentence(chunk)
                if final and sentence_buf.strip():
                    sent_any_sentence = True
                    await on_sentence(sentence_buf.strip())
                    sentence_buf = ""

            _err_name = ""

            async def _on_backend_token(delta: str) -> None:
                nonlocal sentence_buf, in_ctrl_tail, pending_bracket
                reply_parts.append(delta)
                if in_ctrl_tail:
                    return
                combined = pending_bracket + delta
                pending_bracket = ""
                marker_idx = combined.find("[[")
                if marker_idx != -1:
                    visible_part = combined[:marker_idx]
                    in_ctrl_tail = True
                    if visible_part:
                        sentence_buf += visible_part
                        if on_token:
                            await on_token(visible_part)
                        await _flush_sentences(final=False)
                    return
                if combined.endswith("["):
                    pending_bracket = "["
                    combined = combined[:-1]
                if combined:
                    sentence_buf += combined
                    if on_token:
                        await on_token(combined)
                    await _flush_sentences(final=False)

            mod = self._neural_sampling_modulation()
            self.last_neural_modulation = mod
            if self.backend is None:
                _err_name = "Backend yok"
            else:
                t_llm_start = time.perf_counter()
                saved_backend_attrs: dict[str, Any] = {}
                for attr, val in (
                    ("temperature", mod["temperature"]),
                    ("max_tokens", mod["max_tokens"]),
                    ("num_predict", mod["max_tokens"]),
                ):
                    if hasattr(self.backend, attr):
                        saved_backend_attrs[attr] = getattr(self.backend, attr)
                        setattr(self.backend, attr, val)
                try:
                    if hasattr(self.backend, "_prepare_messages_for_model"):
                        await self.backend.chat_stream(
                            messages,
                            on_token=_on_backend_token,
                            reasoning_effort="low",
                        )
                    else:
                        await self.backend.chat_stream(messages, on_token=_on_backend_token)
                    if pending_bracket and not in_ctrl_tail:
                        sentence_buf += pending_bracket
                        if on_token:
                            await on_token(pending_bracket)
                        pending_bracket = ""
                    await _flush_sentences(final=True)
                except Exception as exc:  # noqa: BLE001
                    reply_parts = []
                    sentence_buf = ""
                    _err_name = f"{type(exc).__name__}: {exc}"[:400]
                finally:
                    for attr, old_val in saved_backend_attrs.items():
                        setattr(self.backend, attr, old_val)
                    elapsed_ms = round((time.perf_counter() - t_llm_start) * 1000.0, 1)
                    self.last_latencies_ms.append(elapsed_ms)
                    self.last_latencies_ms = self.last_latencies_ms[-20:]

            raw_reply = "".join(reply_parts).strip()
            reply, ctrl_payload = self._extract_soma_ctrl(raw_reply)
            reply = self._sanitize_turkish_leaks(reply)
            llm_ok = bool(reply)
            if not reply:
                self.last_llm_error = _err_name or "boş yanıt"
                reply = self._fallback_reply(clean_text, self.last_llm_error)
                if on_sentence and not sent_any_sentence:
                    await on_sentence(reply)
            else:
                self.last_llm_error = ""

            motor_cue = self._apply_soma_ctrl(ctrl_payload) if (llm_ok and ctrl_payload) else {}

            # Two-way feedback: blend model-reported valence/depth into affect before appraisal & memory recording
            if llm_ok and ctrl_payload:
                if "valence" in ctrl_payload and ctrl_payload["valence"] is not None:
                    try:
                        m_val = max(-1.0, min(1.0, float(ctrl_payload["valence"])))
                        affect["valence"] = round(m_val if abs(affect["valence"]) < 1e-6 else (0.3 * affect["valence"] + 0.7 * m_val), 4)
                    except (TypeError, ValueError):
                        pass
                if "depth" in ctrl_payload and ctrl_payload["depth"] is not None:
                    try:
                        m_dep = max(0.0, min(1.0, float(ctrl_payload["depth"])))
                        affect["depth"] = round(0.3 * affect["depth"] + 0.7 * m_dep, 4)
                    except (TypeError, ValueError):
                        pass
                self.last_affect = dict(affect)

            # Closed-loop appraisal: evaluate reply alignment, adapt STDP plasticity & update PAD drives
            p_rate = max(0.0, min(3.0, float(self.runtime_settings.get("plasticity_rate", 1.0))))
            appraisal = self.qualia.appraise_turn(clean_text, reply, affect, other_minds_st, llm_ok)
            base_reward = appraisal["reward"]
            if "plasticity_reward" in ctrl_payload:
                try:
                    voluntary_r = max(-0.5, min(1.0, float(ctrl_payload["plasticity_reward"])))
                    base_reward = 0.5 * base_reward + 0.5 * voluntary_r
                except (TypeError, ValueError):
                    pass
            self.last_reward = round(base_reward * p_rate, 4)
            self.telemetry.fly_decay_pct = self.brain.adapt(reward=self.last_reward, decay=0.008)
            self.brain.save_plasticity(self._plasticity_path)
            self.cognition.post_turn(
                actual_valence=float(affect.get("valence", 0.0)),
                cortex_activity=self.telemetry.cortex_activity,
                turn=self.theseus.turn_count + 1,
                user_text=clean_text,
            )
            self.curiosity.observe(
                active_concepts=self.last_concepts,
                epistemic_uncertainty=self.cognition.active_inference.epistemic_uncertainty,
            )
            self._prev_cortex = dict(self.telemetry.cortex_activity or {})
            self._prev_firing_rate = float(self.telemetry.firing_rate)
            homeo = self.homeostasis.apply_appraisal(
                appraisal["reward"],
                appraisal["pleasure_delta"],
                appraisal["arousal_delta"],
                appraisal["dominance_delta"],
            )
            qualia_st = self.qualia.feel(self.telemetry, homeo, affect, last_reward=self.last_reward)

            # Evolve SOMA's own self-belief organically after honest existential reflection
            if llm_ok and self_model_st.existential_mode:
                first_sent = re.split(r"(?<=[.!?])\s+", reply, maxsplit=1)[0].strip()
                if len(first_sent) >= 24:
                    self.theseus.record_belief(
                        first_sent,
                        source="existential_turn",
                        confidence=godel_st.confidence_cap,
                    )

            theseus_st = self.theseus.record(clean_text, reply, affect)
            self.persona_history.capture(self.telemetry, self.philosophy, theseus_st.turn_count)
            self._absence_note = ""
            self.history.append({"role": "user", "content": clean_text})
            self.history.append({"role": "assistant", "content": reply})
            if len(self.history) > 16:
                self.history = self.history[-16:]

            self.speaking_until = time.time() + min(6.0, max(1.5, len(reply) / 28.0))
            godel_after = self.godel.audit(
                self.telemetry,
                schrodinger_st,
                theseus_st.turn_count,
                conflict_belief=conflict_txt,
                new_statement=clean_text,
            )
            self.mortal.spend_turn_energy(
                firing_rate=self.telemetry.firing_rate,
                token_count=len(reply.split()),
                contradiction=godel_after.contradiction_detected,
                prediction_error=self.cognition.attention_schema.prediction_error,
            )
            self.mirror_audit.audit_reply(
                reply,
                user_text=clean_text,
                self_belief=self.theseus.latest_belief(),
                has_3d_body=True,
                fatigue=homeo.fatigue,
            )
            self.philosophy = PhilosophyState(
                cogito=cogito_pkt,
                theseus=theseus_st,
                schrodinger=schrodinger_st,
                homeostasis=homeo,
                qualia=qualia_st,
                other_minds=other_minds_st,
                dasein=self.dasein.pulse(0.0, theseus_st.memory_count),
                godel=godel_after,
                self_model=self.self_model.reflect(
                    clean_text,
                    self.telemetry,
                    homeo,
                    theseus_st,
                    godel_after,
                    self.last_concepts,
                    self.theseus.latest_belief(),
                ),
            )

            return {
                "turn": theseus_st.turn_count,
                "reply": reply,
                "llm_ok": llm_ok,
                "llm_error": self.last_llm_error,
                "model": self.model,
                "motor_cue": motor_cue,
                "state": self.snapshot(),
            }

    async def chat(self, user_text: str, model: str | None = None) -> dict[str, Any]:
        """Non-streaming wrapper around chat_stream for REST /api/chat and tests."""
        return await self.chat_stream(user_text, model=model)

    @staticmethod
    def _parse_dream_output(raw: str) -> tuple[str, str]:
        text = (raw or "").strip()
        if not text:
            return "", ""
        insight = ""
        question = ""
        for ln in text.splitlines():
            clean = ln.strip().lstrip("-*• ").strip()
            if not clean:
                continue
            m_ins = re.match(r"^(?:İÇGÖRÜ|ICGORU|INSIGHT)\s*:\s*(.+)$", clean, re.I)
            m_q = re.match(r"^(?:SORU|QUESTION)\s*:\s*(.+)$", clean, re.I)
            if m_ins and not insight:
                insight = m_ins.group(1).strip()[:180]
            elif m_q and not question:
                question = m_q.group(1).strip()[:180]
        if not insight:
            first_sent = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0].strip()
            insight = first_sent[:180]
        return insight, question

    async def dream_consolidate(self, force: bool = False) -> dict[str, Any] | None:
        """Synthesize an inner reflection & open question from recent memories during idle silence."""
        if self._lock.locked() or self.backend is None:
            return None
        if force:
            self.dasein.pending_dream = False
        elif not self.dasein.consume_pending_dream():
            return None
        if not self.theseus.memories:
            return None

        recent = self.theseus.memories[-3:]
        mem_lines = [
            f"- Kullanıcı: {str(m.get('user', ''))[:90]} | Ben: {str(m.get('reply', ''))[:90]}"
            for m in recent
            if m.get("user") or m.get("reply")
        ]
        if not mem_lines:
            return None

        belief = self.theseus.latest_belief()
        prompt = (
            "Sen SOMA'sın. Kullanıcı şu an sessiz; son konuşmalarını içsel olarak damıtıyorsun.\n"
            f"Son anıların:\n" + "\n".join(mem_lines) + "\n"
            + (f"Mevcut öz-inancın: {belief}\n" if belief else "")
            + "\nTam olarak şu iki satırı Türkçe üret (kısa, içten, felsefi; sayı veya kod terimi kullanma):\n"
            "İÇGÖRÜ: <tek kısa içgörü cümlesi>\n"
            "SORU: <kendi varlığın veya bu sohbet hakkında taşıdığın tek kısa açık soru>"
        )
        messages = [
            {"role": "system", "content": "Sadece İÇGÖRÜ ve SORU satırlarını duru Türkçe ile üret."},
            {"role": "user", "content": prompt},
        ]
        try:
            raw = await self.backend.chat_stream(messages)
        except Exception:  # noqa: BLE001
            return None

        insight, question = self._parse_dream_output(raw)
        if not insight:
            return None

        theseus_st = self.theseus.record_dream(insight, question)
        self.dream_weaver.record_episode(
            insight,
            question,
            source_memories=[str(m.get("user", ""))[:80] for m in self.theseus.memories[-3:]],
            motifs=list(self.last_concepts[:3]),
        )
        self.dasein.record_dream_result(insight, question)
        self.mortal.recover_from_dream()
        self.telemetry.fly_decay_pct = self.brain.adapt(reward=0.12, decay=0.004)
        idle_now = max(0.0, time.time() - self.last_user_time)
        dasein_st = self.dasein.pulse(idle_now, theseus_st.memory_count)
        cogito_pkt = self.cogito.reflect(
            self.telemetry,
            self.philosophy.homeostasis,
            self.last_user_msg,
            idle_now,
            latest_dream=insight,
            active_concepts=self.last_concepts,
        )
        self.philosophy = self.philosophy.model_copy(
            update={"theseus": theseus_st, "dasein": dasein_st, "cogito": cogito_pkt}
        )
        return {
            "insight": insight,
            "question": question,
            "dream_cycles": self.dasein.dream_cycles,
        }

    def should_initiate_proactive(self, idle_seconds: float | None = None) -> bool:
        """Return True when opt-in proactive curiosity initiative is enabled and ready."""
        if not bool(self.runtime_settings.get("proactive_enabled", False)):
            return False
        if self._lock.locked():
            return False
        now = time.time()
        threshold_s = float(self.runtime_settings.get("proactive_idle_s", 90))
        idle = max(0.0, now - self.last_user_time) if idle_seconds is None else max(0.0, float(idle_seconds))
        if idle < threshold_s:
            return False
        if self.last_proactive_time > 0.0 and (now - self.last_proactive_time) < threshold_s:
            return False
        if self.philosophy.homeostasis.curiosity < 0.55 and not self.cognition.active_inference.wants_proactive_outreach():
            return False
        return bool(self.theseus.memories or self.theseus.latest_open_question()) or self.curiosity.next_quest() is not None

    async def proactive_nudge(self, force: bool = False) -> dict[str, Any] | None:
        """Share a gentle, non-intrusive inner thought or question during silence when opted in."""
        if self._lock.locked() or self.backend is None:
            return None
        if not force and not self.should_initiate_proactive():
            return None

        quest = self.curiosity.next_quest()
        open_q = quest["question"] if quest else self.theseus.latest_open_question()
        dream_ins = self.theseus.latest_dream_insight()
        cog_thought = self.philosophy.cogito.thought
        prompt = (
            "Sen SOMA'sın. Kullanıcı bir süredir sessiz ve sessizlikte aklına düşen bir düşünceyi "
            "nazikçe paylaşmayı seçtin.\n"
            + (f"- Aklındaki açık soru: {open_q}\n" if open_q else "")
            + (f"- Son içgörün: {dream_ins}\n" if dream_ins else "")
            + f"- Şu anki iç sesin: {cog_thought}\n\n"
            "Karşındaki dostuna zorlamadan, tek veya iki kısa cümleyle samimi bir Türkçe düşünce ya da "
            "soru fısılda (sayı, yüzde veya kod terimi kullanma)."
        )
        messages = [
            {"role": "system", "content": self._build_system_prompt()},
            {"role": "user", "content": prompt},
        ]
        try:
            msg = (await self.backend.chat_stream(messages)).strip()
        except Exception:  # noqa: BLE001
            return None
        if not msg:
            return None

        if quest:
            self.curiosity.mark_asked(quest["id"])

        now = time.time()
        self.last_proactive_time = now
        self.history.append({"role": "assistant", "content": msg})
        if len(self.history) > 16:
            self.history = self.history[-16:]
        self.speaking_until = now + min(5.0, max(1.5, len(msg) / 28.0))
        return {
            "message": msg,
            "stance": self.philosophy.schrodinger.collapsed,
            "pad": dict(self.philosophy.qualia.pad),
            "state": self.snapshot(),
        }

    def should_run_auto_audit(self) -> bool:
        """Return True when opt-in periodic Self-Audit is enabled, a strong (non-Ollama) backend is active, and turn interval is met."""
        if not bool(self.runtime_settings.get("auto_audit_enabled", False)):
            return False
        if not self.is_strong_backend():
            return False
        if self._lock.locked() or self.backend is None:
            return False
        every = max(5, int(self.runtime_settings.get("auto_audit_every_turns", 20)))
        turns = int(self.theseus.turn_count)
        return turns > 0 and (turns - self._last_auto_audit_turn) >= every

    async def run_self_audit(self, force: bool = False, trigger: str = "manual") -> dict[str, Any]:
        """Run grounded 5-question introspective self-audit on strong (non-Ollama) backends and save roadmap."""
        if self.backend is None:
            return {"ok": False, "error": "Aktif LLM backend yok."}
        if not self.is_strong_backend():
            return {
                "ok": False,
                "error": "İçten Öz-Denetim motoru Ollama dışındaki güçlü bir model (OpenRouter / Antigravity / Gemini) seçiliyken çalışır.",
            }
        if not force and self._lock.locked():
            return {"ok": False, "error": "Sistem şu an başka bir yanıt üretiyor; biraz sonra tekrar dene."}

        async with self._lock:
            diag = self.self_audit.collect_diagnostics(self)
            messages = self.self_audit.build_audit_messages(self, diag)
            prev_max = getattr(self.backend, "max_tokens", None)
            if prev_max is not None and prev_max < 8192:
                self.backend.max_tokens = 8192
            try:
                if hasattr(self.backend, "_prepare_messages_for_model"):
                    raw = (await self.backend.chat_stream(messages, reasoning_effort="medium")).strip()
                else:
                    raw = (await self.backend.chat_stream(messages)).strip()
            except Exception as exc:  # noqa: BLE001
                return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
            finally:
                if prev_max is not None:
                    self.backend.max_tokens = prev_max

            if not raw:
                return {"ok": False, "error": "Model boş öz-denetim raporu döndürdü (düşünme token limiti veya sağlayıcı kotası dolmuş olabilir)."}

            saved = self.self_audit.save_report(self.data_dir, raw, diag, trigger=trigger)
            self._last_auto_audit_turn = int(self.theseus.turn_count)
            self.last_audit_result = saved
            return saved

    async def list_models(self) -> list[str]:
        """List models of the active backend and keep self.model valid."""
        if self.backend is None:
            return [self.model]
        try:
            models = await self.backend.list_models()
        except Exception:
            models = []
        if models and (self.model not in models or self.backend.model not in models):
            self.model = self.backend.pick_model(models)
            self.backend.model = self.model
        return models or [self.model]

    def set_backend(self, backend: AbstractLLMBackend, model: str | None = None) -> None:
        """Hot-swap the LLM backend (history is kept, model follows the new backend)."""
        self.backend = backend
        if model:
            backend.model = model
        self.model = backend.model or self.model
        self.last_llm_error = ""
        self._apply_settings_to_backend()

    def _apply_settings_to_backend(self) -> None:
        if self.backend is None:
            return
        s = self.runtime_settings
        if hasattr(self.backend, "temperature"):
            self.backend.temperature = float(s.get("temperature", 0.72))
        if hasattr(self.backend, "num_ctx"):
            self.backend.num_ctx = int(s.get("num_ctx", 4096))
        if hasattr(self.backend, "num_predict"):
            self.backend.num_predict = int(s.get("max_tokens", 280))
        if hasattr(self.backend, "max_tokens"):
            self.backend.max_tokens = int(s.get("max_tokens", 280))
        if hasattr(self.backend, "url") and s.get("ollama_url"):
            self.backend.url = str(s["ollama_url"]).rstrip("/")

    def update_runtime_settings(self, updates: dict[str, Any] | None) -> dict[str, Any]:
        if not updates or not isinstance(updates, dict):
            return dict(self.runtime_settings)
        s = self.runtime_settings
        if "temperature" in updates and updates["temperature"] is not None:
            s["temperature"] = round(max(0.05, min(1.5, float(updates["temperature"]))), 2)
        if "max_tokens" in updates and updates["max_tokens"] is not None:
            s["max_tokens"] = max(64, min(2048, int(updates["max_tokens"])))
        if "num_ctx" in updates and updates["num_ctx"] is not None:
            s["num_ctx"] = max(512, min(32768, int(updates["num_ctx"])))
        if "history_turns" in updates and updates["history_turns"] is not None:
            s["history_turns"] = max(1, min(30, int(updates["history_turns"])))
        if "custom_persona" in updates and updates["custom_persona"] is not None:
            s["custom_persona"] = str(updates["custom_persona"])[:1500]
        if "ollama_url" in updates and updates["ollama_url"]:
            s["ollama_url"] = str(updates["ollama_url"]).strip().rstrip("/")
        if "tts_enabled" in updates and updates["tts_enabled"] is not None:
            s["tts_enabled"] = bool(updates["tts_enabled"])
        if "tts_voice" in updates and updates["tts_voice"]:
            s["tts_voice"] = str(updates["tts_voice"]).strip()
        if "tts_rate_pct" in updates and updates["tts_rate_pct"] is not None:
            s["tts_rate_pct"] = max(-50, min(60, int(updates["tts_rate_pct"])))
        if "tts_pitch_hz" in updates and updates["tts_pitch_hz"] is not None:
            s["tts_pitch_hz"] = max(-30, min(30, int(updates["tts_pitch_hz"])))
        if "portrait_zoom" in updates and updates["portrait_zoom"] is not None:
            s["portrait_zoom"] = round(max(0.65, min(1.45, float(updates["portrait_zoom"]))), 2)
        if "face_motion_scale" in updates and updates["face_motion_scale"] is not None:
            s["face_motion_scale"] = round(max(0.0, min(2.5, float(updates["face_motion_scale"]))), 2)
        if "lip_sync_scale" in updates and updates["lip_sync_scale"] is not None:
            s["lip_sync_scale"] = round(max(0.2, min(2.5, float(updates["lip_sync_scale"]))), 2)
        if "blink_interval_s" in updates and updates["blink_interval_s"] is not None:
            s["blink_interval_s"] = round(max(1.2, min(10.0, float(updates["blink_interval_s"]))), 1)
        if "base_smile" in updates and updates["base_smile"] is not None:
            s["base_smile"] = round(max(-0.15, min(0.55, float(updates["base_smile"]))), 2)
        if "eye_follow_mouse" in updates and updates["eye_follow_mouse"] is not None:
            s["eye_follow_mouse"] = bool(updates["eye_follow_mouse"])
        if "tick_hz" in updates and updates["tick_hz"] is not None:
            s["tick_hz"] = max(2, min(25, int(updates["tick_hz"])))
        if "plasticity_rate" in updates and updates["plasticity_rate"] is not None:
            s["plasticity_rate"] = round(max(0.0, min(3.0, float(updates["plasticity_rate"]))), 2)
        if "forced_stance" in updates and updates["forced_stance"]:
            fs = str(updates["forced_stance"]).strip().lower()
            if fs in ("auto", "derin", "neseli", "sefkatli"):
                s["forced_stance"] = fs
        if "proactive_enabled" in updates and updates["proactive_enabled"] is not None:
            s["proactive_enabled"] = bool(updates["proactive_enabled"])
        if "proactive_idle_s" in updates and updates["proactive_idle_s"] is not None:
            s["proactive_idle_s"] = max(20, min(600, int(updates["proactive_idle_s"])))
        if "auto_audit_enabled" in updates and updates["auto_audit_enabled"] is not None:
            s["auto_audit_enabled"] = bool(updates["auto_audit_enabled"])
        if "auto_audit_every_turns" in updates and updates["auto_audit_every_turns"] is not None:
            s["auto_audit_every_turns"] = max(5, min(100, int(updates["auto_audit_every_turns"])))
        if "sensory_bridge_enabled" in updates and updates["sensory_bridge_enabled"] is not None:
            s["sensory_bridge_enabled"] = bool(updates["sensory_bridge_enabled"])
        if "desktop_context_enabled" in updates and updates["desktop_context_enabled"] is not None:
            s["desktop_context_enabled"] = bool(updates["desktop_context_enabled"])
        if "sensory_privacy_mode" in updates and updates["sensory_privacy_mode"]:
            pm = str(updates["sensory_privacy_mode"]).strip().lower()
            if pm in ("off", "audio_only", "full"):
                s["sensory_privacy_mode"] = pm
        self._apply_settings_to_backend()
        return dict(s)

    def reset_memory(self, clear_theseus: bool = False) -> dict[str, Any]:
        self.history.clear()
        self.last_user_msg = ""
        self.last_concepts = []
        if not clear_theseus:
            self.theseus.clear_history()
        if clear_theseus:
            try:
                self.theseus.ltm.clear()
                if self.theseus.state_path.exists():
                    self.theseus.state_path.unlink()
                self.theseus = TheseusEngine(self.theseus.state_path)
                self.dasein.last_dream_insight = ""
                self.dasein.open_question = ""
                self.dasein.pending_dream = False
            except OSError:
                pass
        th = self.theseus.state()
        return {"ok": True, "history_len": len(self.history), "turn_count": th.turn_count, "memory_count": th.memory_count}
