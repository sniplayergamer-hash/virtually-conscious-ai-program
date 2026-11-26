"""Tests for SOMA MIND v3 Model-Agnostic Cognitive Core (GWT + AST + Active Inference + CoALA)."""
from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from soma.backends.base import AbstractLLMBackend
from soma.cognition import ActiveInferenceEngine, AttentionSchema, CognitiveCore, GlobalWorkspace, WorkspaceSignal
from soma.mind import SomaMind
from soma.server import create_app


class _StubBackend(AbstractLLMBackend):
    kind = "dummy"
    label = "Stub"
    model = "stub-1"

    async def list_models(self) -> list[str]:
        return ["stub-1"]

    async def chat_stream(self, messages, on_token=None, **_kwargs) -> str:
        reply = "Seninle konuşurken içsel odağım berraklaşıyor."
        if on_token:
            await on_token(reply)
        return reply


def test_global_workspace_salience_gating_and_dedup() -> None:
    gw = GlobalWorkspace(max_winners=3)
    winners = gw.compete([
        WorkspaceSignal("theseus", "ani", "Eski bir anı", 0.60),
        WorkspaceSignal("theseus", "ani", "Daha güçlü bir anı", 0.85),
        WorkspaceSignal("godel", "celiski", "Çelişki fark edildi", 0.95),
        WorkspaceSignal("flywire", "cagrisim", "Çağrışım: yıldız", 0.78),
        WorkspaceSignal("sensory", "ortam", "Masaüstü: kodlama", 0.40),
    ])
    assert len(winners) == 3
    assert winners[0].tag == "celiski"
    assert winners[1].tag == "ani" and "Daha güçlü" in winners[1].summary
    assert winners[2].tag == "cagrisim"


def test_attention_schema_prediction_and_reconciliation() -> None:
    ast = AttentionSchema()
    pre = ast.predict_before_turn(
        user_text="Varoluş ve zaman üzerine derin bir soru sormak istiyorum.",
        affect={"valence": 0.1, "depth": 0.8, "warmth": 0.4, "novelty": 0.3},
        active_concepts=["varoluş", "zaman"],
        fatigue=0.1,
    )
    assert pre["predicted_cortex"] == "düşünce alanı"
    assert "varoluş" in pre["focus_target"]

    # Matching cortex + close valence -> low prediction error
    post_ok = ast.reconcile_after_turn(
        actual_valence=0.12,
        cortex_activity={"concept_reservoir": 0.82, "working_memory": 0.40},
    )
    assert post_ok["prediction_error"] < 0.15
    assert post_ok["self_coherence"] >= 0.85

    # Surprising shift -> higher prediction error
    post_surprise = ast.reconcile_after_turn(
        actual_valence=-0.85,
        cortex_activity={"mirror_empathy": 0.91, "concept_reservoir": 0.20},
    )
    assert post_surprise["prediction_error"] > 0.4


def test_active_inference_policy_selection() -> None:
    aif = ActiveInferenceEngine()
    calm = aif.evaluate(
        prediction_error=0.05,
        curiosity=0.4,
        fatigue=0.2,
        warmth=0.6,
        epistemic_humility=0.3,
        contradiction_detected=False,
        has_open_question=False,
        idle_seconds=5.0,
    )
    assert calm["selected_action"] == "steady_presence"

    inquire = aif.evaluate(
        prediction_error=0.5,
        curiosity=0.8,
        fatigue=0.2,
        warmth=0.7,
        epistemic_humility=0.7,
        contradiction_detected=True,
        has_open_question=True,
        idle_seconds=60.0,
    )
    assert inquire["selected_action"] == "proactive_inquire"
    assert aif.wants_proactive_outreach() is True


def test_cognition_end_to_end_server_and_moment_compiler(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path, max_neurons=300, backend=_StubBackend())
    with TestClient(app) as client:
        r_chat = client.post("/api/chat", json={"message": "Bugün biraz derin düşüncelere daldım, sen ne hissediyorsun?"})
        assert r_chat.status_code == 200
        body = r_chat.json()
        assert "cognition" in body["state"]
        cog = body["state"]["cognition"]
        assert "workspace" in cog
        assert "attention_schema" in cog
        assert "active_inference" in cog
        assert "Şu Anki Bilinç Sahnen" in cog["moment_summary"]

        r_cog = client.get("/api/cognition")
        assert r_cog.status_code == 200
        c_data = r_cog.json()
        assert c_data["ok"] is True
        assert 0.0 <= c_data["active_inference"]["free_energy"] <= 1.0
        assert 0.0 <= c_data["attention_schema"]["self_coherence"] <= 1.0


def test_cognitive_core_trace_recording_and_list_get() -> None:
    core = CognitiveCore(max_workspace_winners=2)
    long_msg = "A" * 100

    core.pre_turn(
        user_text=long_msg,
        affect={"valence": 0.2, "depth": 0.6, "warmth": 0.5, "novelty": 0.3},
        active_concepts=["zaman"],
        fatigue=0.1,
    )
    core.broadcast_and_compile(
        associations=["yıldız", "hafıza"],
        recalled_memories=[{"user": "eski bir iz"}],
        dream_insight="sessiz bir içgörü",
        open_question="neden?",
        absence_note="",
        belief_tension="eski ve yeni arasında gerilim",
        desktop_category="kodlama",
        sensory_arousal_boost=0.0,
        curiosity=0.7,
        fatigue=0.1,
        warmth=0.5,
        epistemic_humility=0.4,
        contradiction_detected=True,
        idle_seconds=2.0,
    )
    assert len(core.workspace.last_ranked) >= 3
    core.post_turn(actual_valence=0.25, cortex_activity={"concept_reservoir": 0.8}, user_text=long_msg)

    core.broadcast_and_compile(
        associations=["ayna"],
        recalled_memories=[],
        dream_insight="",
        open_question="",
        absence_note="",
        belief_tension="",
        desktop_category="",
        sensory_arousal_boost=0.0,
        curiosity=0.3,
        fatigue=0.2,
        warmth=0.6,
        epistemic_humility=0.2,
        contradiction_detected=False,
        idle_seconds=1.0,
    )
    core.post_turn(actual_valence=0.3, cortex_activity={"working_memory": 0.7}, user_text="İkinci tur")

    listed = core.list_traces(limit=10)
    assert [t["turn"] for t in listed] == [2, 1]
    assert set(listed[0].keys()) == {"turn", "ts", "user_preview", "winner_tags", "prediction_error", "policy"}
    assert len(core.list_traces(limit=1)) == 1

    t1 = core.get_trace(1)
    assert t1 is not None
    assert len(t1["user_preview"]) == 80
    assert len(t1["winners"]) == 2
    assert sum(1 for c in t1["candidates"] if c["won"]) == 2
    assert sum(1 for c in t1["candidates"] if not c["won"]) == len(t1["candidates"]) - 2
    assert t1["active_inference"]["selected_action"] == listed[1]["policy"]
    assert core.get_trace(999) is None


def test_mind_chat_records_cognition_trace_with_turn(tmp_path: Path) -> None:
    mind = SomaMind(data_dir=tmp_path, max_neurons=300, backend=_StubBackend())
    r1 = asyncio.run(mind.chat("İlk mesaj: hafıza ve bilinç üzerine."))
    r2 = asyncio.run(mind.chat("İkinci mesaj: içsel odak nasıl?"))
    assert r1["turn"] == 1
    assert r2["turn"] == 2
    assert mind.theseus.turn_count == 2

    tr2 = mind.cognition.get_trace(2)
    assert tr2 is not None
    assert tr2["turn"] == 2
    assert "İkinci mesaj" in tr2["user_preview"]
    assert [t["turn"] for t in mind.cognition.list_traces()] == [2, 1]
