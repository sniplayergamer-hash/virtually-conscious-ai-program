"""Tests for SOMA MIND upgrades: SQLite LTM + Dream Consolidation, Bidirectional Engrams, and SensoryBridge."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from soma.backends.base import AbstractLLMBackend
from soma.brain import SomaBrain
from soma.connectome import load_connectome
from soma.engines.theseus import TheseusEngine, extract_core_facts_from_text
from soma.schemas import BrainConfig
from soma.sensory_bridge import SensoryBridge, classify_window_title
from soma.server import create_app


class _DummyBackend(AbstractLLMBackend):
    kind = "dummy"
    label = "Dummy"
    model = "dummy-1"

    async def list_models(self) -> list[str]:
        return ["dummy-1"]

    async def chat_stream(self, messages, on_token=None, **_kwargs) -> str:
        reply = "Seni duyuyorum dostum, zihnimde yeni çağrışımlar uyandı."
        if on_token:
            await on_token(reply)
        return reply


def test_sqlite_ltm_retains_and_recalls_beyond_30_turns(tmp_path: Path) -> None:
    th = TheseusEngine(tmp_path / "soma_state.json")
    th.record("Yıldızlar ve kuantum dolanıklığı üzerine konuşalım.", "İlginç bir başlangıç.", {"valence": 0.4, "depth": 0.7})
    for i in range(2, 36):
        th.record(f"Gündelik sohbet turu {i}", f"Yanıt {i}", {"valence": 0.1, "depth": 0.1})

    # Rolling JSON window stays capped at 30, while SQLite LTM keeps all 35 turns + dream consolidation node
    assert len(th.memories) == 30
    assert th.ltm.stats()["episode_count"] == 35
    assert th.ltm.stats()["dream_node_count"] >= 1

    hits = th.recall("kuantum dolanıklığı", limit=3)
    assert any("kuantum" in str(h.get("user", "")).lower() for h in hits)


def test_extended_core_fact_extraction() -> None:
    facts = extract_core_facts_from_text("Benim adım Mehmet, İzmir'de yaşıyorum. Projem soma_mind ve satranç oynamayı çok seviyorum.")
    assert facts.get("kullanici_adi") == "Mehmet"
    assert facts.get("sehir") == "İzmir"
    assert facts.get("aktif_proje") == "soma_mind"
    assert "satranç" in facts.get("ilgi_alani", "").lower()


def test_bidirectional_engram_recall_and_vectorized_stdp(tmp_path: Path) -> None:
    conn = load_connectome(tmp_path, max_neurons=600)
    brain = SomaBrain(conn, BrainConfig(max_neurons=600))

    c1 = brain.stimulate_concepts("yıldız galaksi")
    assert "yıldız" in c1
    for _ in range(2):
        brain.step({"valence": 0.5, "arousal": 0.7, "novelty": 0.6, "silence": 0.0, "warmth": 0.6})

    # Read back co-activated engram excluding the current turn's direct word
    brain.stimulate_concepts("sessizlik")
    assoc = brain.recall_associations(exclude=["sessizlik"], top_k=3, min_activity=0.01)
    assert any(tok in assoc for tok in ("yıldız", "galaksi"))

    decay_pct = brain.adapt(reward=0.8, decay=0.005)
    assert decay_pct > 0.0
    p_file = tmp_path / "plasticity.npz"
    brain.save_plasticity(p_file)
    assert p_file.with_suffix(".engrams.json").is_file()

    brain2 = SomaBrain(conn, BrainConfig(max_neurons=600))
    assert brain2.load_plasticity(p_file) is True
    assert "yıldız" in brain2._engram_index


def test_sensory_bridge_privacy_and_desktop_classification() -> None:
    assert classify_window_title("mind.py - soma_mind - Visual Studio Code") == "kodlama"
    assert classify_window_title("Blender 4.2 - soma_head.blend") == "3b_tasarim"

    sb = SensoryBridge(ttl_seconds=10.0)
    # In audio_only mode, camera fields are ignored and desktop_title requires desktop_enabled=True
    st = sb.ingest(
        {"mic_energy": 0.8, "speech_rate": 0.6, "camera_valence": 0.9, "presence": 1.0, "desktop_title": "VS Code"},
        privacy_mode="audio_only",
        desktop_enabled=False,
    )
    assert st["mic_energy"] == 0.8
    assert st["presence"] is None
    assert st["desktop_category"] == ""
    assert st["arousal_boost"] > 0.2

    st2 = sb.ingest(
        {"camera_valence": 0.8, "presence": 1.0, "desktop_title": "Blender"},
        privacy_mode="full",
        desktop_enabled=True,
    )
    assert st2["presence"] == 1.0
    assert st2["desktop_category"] == "3b_tasarim"
    assert st2["valence_bias"] > 0.1


def test_server_sensory_and_memory_search_endpoints(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path, max_neurons=400, backend=_DummyBackend())
    with TestClient(app) as client:
        r_chat = client.post("/api/chat", json={"message": "Merhaba, uzay ve felsefe üzerine konuşalım."})
        assert r_chat.status_code == 200
        body = r_chat.json()
        assert body["llm_ok"] is True
        assert "associations" in body["state"]
        assert "sensory_bridge" in body["state"]

        r_search = client.get("/api/memory/search", params={"q": "felsefe", "limit": 3})
        assert r_search.status_code == 200
        s_data = r_search.json()
        assert s_data["ok"] is True
        assert s_data["count"] >= 1

        r_sens = client.post("/api/sensory", json={"mic_energy": 0.75, "speech_rate": 0.5})
        assert r_sens.status_code == 200
        assert r_sens.json()["ok"] is True
        assert r_sens.json()["sensory"]["mic_energy"] == 0.75


def test_absence_awareness_and_presence_prompt(tmp_path: Path) -> None:
    import time
    from soma.mind import SomaMind

    th = TheseusEngine(tmp_path / "soma_state.json")
    th.record("Merhaba", "Selam", {"valence": 0.2, "depth": 0.2})
    th.last_interaction_ts = time.time() - 5 * 3600
    th._save()

    mind = SomaMind(data_dir=tmp_path, max_neurons=200, backend=_DummyBackend())
    prompt = mind._build_system_prompt()
    assert "saatlik bir aradan sonra" in prompt
    assert "Anlatma, hissettir" in prompt
    assert "madde listesi yapma" in prompt
