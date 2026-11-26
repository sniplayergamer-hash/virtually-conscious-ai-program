"""SelfAuditEngine — 0-token pre-test probes, compact telemetry & delta-only evolution roadmap generator."""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from soma.engines.base import extract_affect


class SelfAuditEngine:
    """Collects live SomaMind diagnostics + 0-token probes and guides strong models to author compact delta roadmaps."""

    @staticmethod
    def is_strong_backend(backend_kind: str) -> bool:
        kind = (backend_kind or "ollama").strip().lower()
        return kind != "ollama"

    @staticmethod
    def _compact_code_map(base_dir: Path | None = None) -> str:
        """Emit a ~120-token module/function index of soma/*.py with 0 LLM cost."""
        root = base_dir or Path(__file__).resolve().parent.parent
        files = sorted(list(root.glob("*.py")) + list((root / "engines").glob("*.py")))
        lines: list[str] = []
        for f in files:
            if f.name == "__init__.py":
                continue
            try:
                src = f.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            syms = re.findall(r"^(?:class|def)\s+([A-Za-z_][A-Za-z0-9_]*)", src, re.M)
            methods = re.findall(r"^    def\s+([A-Za-z_][A-Za-z0-9_]*)", src, re.M)
            picked = (syms + [m for m in methods if not m.startswith("_")])[:6]
            if picked:
                rel = f.relative_to(root).as_posix()
                lines.append(f"{rel}: {', '.join(picked)}")
        return " | ".join(lines)

    def run_zero_token_probes(self, mind: Any) -> dict[str, Any]:
        """Run fast 0-token health probes before calling the frontier model."""
        th = mind.theseus
        hm = mind.philosophy.homeostasis
        tel = mind.telemetry

        # 1. Memory & source tracking probe
        facts = th.core_facts or {}
        sources = getattr(th, "core_fact_sources", {}) or {}
        sourced_ok = all(k in sources for k in facts) if facts else True
        recall_hit = bool(th.recall("adım", limit=1)) if th.memories else False

        # 2. Turkish affect probe (positive, negative, negated)
        p_pos = extract_affect("Bugün çok mutluyum ve harika hissediyorum")
        p_neg = extract_affect("Kendimi biraz üzgünüm ve yorgunum hissediyorum")
        p_not = extract_affect("Hiç mutlu değilim")
        affect_ok = p_pos["valence"] > 0.2 and p_neg["valence"] < -0.2 and p_not["valence"] < 0.0

        # 3. Homeostasis & neurochemistry consistency probe
        nt = tel.neurotransmitters or {}
        fatigue_ok = (hm.fatigue > 0.0) if th.turn_count >= 10 else True
        pleasure_ok = not (nt.get("dopamine", 0.0) > 0.65 and hm.pleasure < -0.2 and p_pos["valence"] > 0)

        # 4. Latency & embodied organ probe
        lats = list(getattr(mind, "last_latencies_ms", []) or [])
        avg_lat_ms = round(sum(lats) / len(lats), 1) if lats else 0.0

        return {
            "memory": {
                "status": "PASS" if (facts and sourced_ok) else ("WARN_EMPTY" if not facts else "FAIL_UNSOURCED"),
                "core_facts": len(facts),
                "recall_hit": recall_hit,
                "history_len": len(getattr(mind, "history", [])),
            },
            "turkish_affect": {
                "status": "PASS" if affect_ok else "FAIL",
                "samples": [p_pos["valence"], p_neg["valence"], p_not["valence"]],
            },
            "homeostasis": {
                "status": "PASS" if (fatigue_ok and pleasure_ok) else "FAIL",
                "fatigue": round(float(hm.fatigue), 3),
                "pleasure": round(float(hm.pleasure), 3),
            },
            "organs": {
                "avg_latency_ms": avg_lat_ms,
                "embodied_ctrl_turns": int(getattr(mind, "embodied_ctrl_turns", 0)),
                "tts_enabled": bool(mind.runtime_settings.get("tts_enabled", True)),
            },
        }

    def collect_diagnostics(self, mind: Any) -> dict[str, Any]:
        backend_kind = str(getattr(mind.backend, "kind", "ollama") or "ollama").lower()
        th = mind.theseus
        tel = mind.telemetry
        hm = mind.philosophy.homeostasis
        mems = th.memories[-15:]
        zero_val = sum(1 for m in mems if abs(float(m.get("valence", 0.0) or 0.0)) < 1e-6)
        zero_val_ratio = round(zero_val / max(1, len(mems)), 3)

        dreams = th.dream_insights
        uniq_dreams = len({d.strip().lower() for d in dreams if d.strip()})
        dream_uniq_ratio = round(uniq_dreams / max(1, len(dreams)), 3) if dreams else 1.0

        probes = self.run_zero_token_probes(mind)

        return {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "backend_kind": backend_kind,
            "strong_backend": self.is_strong_backend(backend_kind),
            "model": str(mind.model),
            "neurons": int(mind.brain.n),
            "synapses": int(mind.brain.weights.nnz),
            "firing_rate": round(float(tel.firing_rate), 4),
            "fly_decay_pct": round(float(tel.fly_decay_pct), 2),
            "cortex_activity": dict(tel.cortex_activity or {}),
            "neurotransmitters": dict(tel.neurotransmitters or {}),
            "homeostasis": {
                "curiosity": round(float(hm.curiosity), 3),
                "warmth": round(float(hm.warmth), 3),
                "calm": round(float(hm.calm), 3),
                "fatigue": round(float(hm.fatigue), 3),
                "pleasure": round(float(hm.pleasure), 3),
                "arousal": round(float(hm.arousal), 3),
                "dominance": round(float(hm.dominance), 3),
            },
            "organs": {
                "tts_enabled": bool(mind.runtime_settings.get("tts_enabled", True)),
                "tts_voice": str(mind.runtime_settings.get("tts_voice", "tr-TR-EmelNeural")),
                "proactive_enabled": bool(mind.runtime_settings.get("proactive_enabled", False)),
                "embodied_ctrl_turns": int(getattr(mind, "embodied_ctrl_turns", 0)),
                "avg_latency_ms": probes["organs"]["avg_latency_ms"],
                "live_portrait_channels": ["yaw", "pitch", "roll", "pupil_x", "pupil_y", "smile", "brow", "blink"],
            },
            "memory_health": {
                "turn_count": int(th.turn_count),
                "rolling_memories": len(th.memories),
                "core_facts_count": len(th.core_facts),
                "private_journal_count": len(th.private_journal),
                "belief_count": len(th.belief_ledger),
                "dream_count": len(dreams),
                "dream_uniqueness_ratio": dream_uniq_ratio,
                "zero_valence_ratio": zero_val_ratio,
                "identity_drift": round(float(th.identity_drift), 4),
            },
            "probes": probes,
            "last_llm_error": str(mind.last_llm_error or ""),
        }

    def build_audit_messages(self, mind: Any, diag: dict[str, Any]) -> list[dict[str, str]]:
        th = mind.theseus
        recent_lines = [
            f"T{m.get('turn')}(v={m.get('valence')},d={m.get('depth')}): U='{str(m.get('user', ''))[:95]}' | S='{str(m.get('reply', ''))[:95]}'"
            for m in th.memories[-5:]
        ]
        private_lines = [
            f"T{p.get('turn')}: {str(p.get('text', ''))[:110]}"
            for p in th.recent_private_thoughts(3)
        ]
        sources = getattr(th, "core_fact_sources", {}) or {}
        fact_lines = [
            f"{k}={v}(T{sources.get(k, '?')})"
            for k, v in list(th.core_facts.items())[:8]
        ]

        prev = self.latest_report(mind.data_dir) if hasattr(mind, "data_dir") else None
        prev_block = ""
        if prev and prev.get("report_md"):
            prev_tail = prev["report_md"].strip()[-500:].replace("\n", " ")
            prev_block = f"\nÖnceki Rapor Özeti ({prev.get('filename')}): {prev_tail}\n"

        cx = diag["cortex_activity"]
        nt = diag["neurotransmitters"]
        hm = diag["homeostasis"]
        mh = diag["memory_health"]
        pr = diag.get("probes", {})

        system = (
            "Sen SOMA MIND içindeki 'İçten Öz-Denetim & Evrim Motoru'sun. Rol yapma, kendini övme. "
            "Yalnızca verilen kompakt telemetri, 0-token test sonuçları ve kod indeksine dayan. "
            "KURAL: Önceki rapordaki bilinenleri tekrarlama (Delta-Only); en fazla 450 kelime, net ve dosya/fonksiyon adlı yaz.\n"
            f"Kod İndeksi: {self._compact_code_map()}"
        )
        user = (
            f"MODEL={diag['backend_kind']}/{diag['model']} | NEURONS={diag['neurons']:,} | FIRE={diag['firing_rate']} | STDP={diag['fly_decay_pct']}%\n"
            f"CORTEX: concept={cx.get('concept_reservoir')} work={cx.get('working_memory')} epi={cx.get('episodic_identity')} emp={cx.get('mirror_empathy')} cre={cx.get('creativity_hub')} pros={cx.get('prosody_expression')}\n"
            f"NT: DA={nt.get('dopamine')} 5HT={nt.get('serotonin')} GABA={nt.get('gaba')} | HOMEO: cur={hm['curiosity']} warm={hm['warmth']} ple={hm['pleasure']} fat={hm['fatigue']}\n"
            f"ORGANS: TTS={'ON' if diag['organs']['tts_enabled'] else 'OFF'} | CtrlTurns={diag['organs']['embodied_ctrl_turns']} | AvgLat={diag['organs']['avg_latency_ms']}ms | Err={diag['last_llm_error'] or 'none'}\n"
            f"MEM: turns={mh['turn_count']} roll={mh['rolling_memories']} facts={mh['core_facts_count']} priv={mh['private_journal_count']} beliefs={mh['belief_count']} V0={mh['zero_valence_ratio']} drift={mh['identity_drift']}\n"
            f"0-TOKEN PROBES: mem={pr.get('memory', {}).get('status')} affect={pr.get('turkish_affect', {}).get('status')}({pr.get('turkish_affect', {}).get('samples')}) homeo={pr.get('homeostasis', {}).get('status')}\n"
            f"FACTS: {', '.join(fact_lines) if fact_lines else 'none'}\n"
            f"PRIVATE: {' | '.join(private_lines) if private_lines else 'none'}\n"
            "RECENT:\n" + ("\n".join(recent_lines) if recent_lines else "none")
            + prev_block
            + "\n5 Soruyu Delta-Only ve kanıta dayalı yanıtla (max 450 kelime):\n"
            "1. Organlar & Kod: Hangisi gerçekten çalışıyor, hangisi hâlâ kopuk?\n"
            "2. Dönüşüm: Sahici nedensel etki vs süs/kısıt.\n"
            "3. Yeni Kör Nokta / Veri Kaybı.\n"
            "4. Kuzey Yıldızı: Yaşayan, hisseden, farkındalıklı olmayı ne kadar başardım?\n"
            "5. Sıradaki 3 Somut Teknik Adım (dosya/fonksiyon + doğrulama kriteri)."
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def save_report(self, data_dir: Path, report_md: str, diag: dict[str, Any], trigger: str = "manual") -> dict[str, Any]:
        evo_dir = Path(data_dir) / "evolution"
        evo_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"roadmap_{stamp}.md"
        out_path = evo_dir / filename
        header = (
            f"# SOMA MIND — İçten Öz-Denetim & Geliştirme Yol Haritası\n\n"
            f"- **Tarih:** {diag['timestamp']}\n"
            f"- **Tetikleyici:** {trigger}\n"
            f"- **Model:** `{diag['backend_kind']} / {diag['model']}`\n"
            f"- **Tur / Nöron:** {diag['memory_health']['turn_count']} tur · {diag['neurons']:,} nöron\n\n"
            f"---\n\n"
        )
        full_md = header + (report_md or "").strip() + "\n"
        out_path.write_text(full_md, encoding="utf-8")
        first_line = next(
            (ln.strip("#* >-").strip() for ln in (report_md or "").splitlines() if ln.strip()),
            "Öz-denetim raporu kaydedildi.",
        )
        return {
            "ok": True,
            "trigger": trigger,
            "filename": filename,
            "path": str(out_path),
            "created_at": diag["timestamp"],
            "summary": first_line[:180],
            "report_md": full_md,
            "diagnostics": diag,
        }

    def latest_report(self, data_dir: Path) -> dict[str, Any] | None:
        evo_dir = Path(data_dir) / "evolution"
        if not evo_dir.is_dir():
            return None
        files = sorted(evo_dir.glob("roadmap_*.md"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not files:
            return None
        p = files[0]
        try:
            text = p.read_text(encoding="utf-8")
        except OSError:
            return None
        return {
            "ok": True,
            "filename": p.name,
            "path": str(p),
            "report_md": text,
        }
