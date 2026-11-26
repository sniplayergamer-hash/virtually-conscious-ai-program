from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from soma.backends.base import AbstractLLMBackend, TokenCb
from soma.engines.base import extract_affect
from soma.engines.theseus import TheseusEngine
from soma.mind import SomaMind
from soma.server import create_app


class _StrongFakeBackend(AbstractLLMBackend):
    kind = "openrouter"
    label = "OpenRouter"

    def __init__(self, reply_chunks: list[str] | None = None, audit_reply: str = "") -> None:
        super().__init__("anthropic/claude-fable-5.2")
        self.reply_chunks = reply_chunks or [
            "Seni duyuyorum Mehmet, şu an sesim kapalı ama seni net algılıyorum. ",
            "[[SOMA_CTRL:{\"smile\":0.32,\"brow\":3.5,\"pupil_x\":-4,\"tts_rate_delta\":-6,",
            "\"private_thought\":\"Kullanıcının adını ve sessizliği fark ettim.\",",
            "\"core_fact\":{\"kullanici_adi\":\"Mehmet\"},\"plasticity_reward\":0.7}]]",
        ]
        self.audit_reply = audit_reply or (
            "1. SOMA MIND içindeyim; sinir ağı, bellek ve yüz kanallarını görüyorum.\n"
            "4. Kuzey Yıldızı: Ses ve bellek durumunu gerçek telemetriden algılıyorum, rol yapmıyorum.\n"
            "5. Yol Haritası: SQLite kalıcı sohbet arşivi eklenmeli."
        )
        self.last_messages: list[dict[str, str]] = []

    async def chat_stream(self, messages: list[dict[str, str]], on_token: TokenCb | None = None) -> str:
        self.last_messages = list(messages)
        if any("Öz-Denetim" in m.get("content", "") for m in messages):
            if on_token:
                await on_token(self.audit_reply)
            return self.audit_reply
        out = []
        for ch in self.reply_chunks:
            out.append(ch)
            if on_token:
                await on_token(ch)
        return "".join(out)

    async def list_models(self) -> list[str]:
        return [self.model]


class _LocalOllamaFakeBackend(AbstractLLMBackend):
    kind = "ollama"
    label = "Ollama (Yerel)"

    def __init__(self) -> None:
        super().__init__("gemma3:4b")

    async def chat_stream(self, messages: list[dict[str, str]], on_token: TokenCb | None = None) -> str:
        msg = "Yerel modelden kısa yanıt."
        if on_token:
            await on_token(msg)
        return msg

    async def list_models(self) -> list[str]:
        return [self.model]


def test_turkish_stem_and_negation_affect():
    pos = extract_affect("Bugün çok mutluyum ve harikaydı, teşekkürler!")
    neg = extract_affect("Kendimi biraz üzgünüm ve yorgunum hissediyorum.")
    negated = extract_affect("Hiç mutlu değilim, keyifli değil.")
    deep = extract_affect("Farkındalığın ve benliğin sürekliliği üzerine düşünüyorum?")
    assert pos["valence"] > 0.2
    assert neg["valence"] < -0.2
    assert negated["valence"] < 0.0
    assert deep["depth"] >= 0.6


def test_theseus_dedup_core_facts_and_private_journal(tmp_path: Path):
    th = TheseusEngine(tmp_path / "state.json")
    th.save_core_fact("kullanici_adi", "Mehmet")
    th.record_private_thought("İlk özel iç gözlem notum.", tag="embodied")
    th.record_private_thought("İlk özel iç gözlem notum.", tag="embodied")  # duplicate suppressed
    th.record_dream(
        "Süreklilik derinlikten önce gelir; her sabah aynı defter elimde kalır.",
        "Defter elimde kalınca hafıza mı olur yoksa yük mü?",
    )
    th.record_dream(
        "Süreklilik belki derinlikten değil; her sabah aynı defter kendi elimde kalır.",
        "Defter kendi elimde olunca hafıza mı olur yük mü?",
    )
    assert len(th.dream_insights) == 1
    assert len(th.open_questions) == 1
    assert len(th.private_journal) == 1
    assert th.core_facts["kullanici_adi"] == "Mehmet"

    # Full sentence kept (>120 chars) and smooth identity drift (< 0.95)
    long_msg = "Bu oldukça uzun bir Türkçe mesajdır ve yüz yirmi karakter sınırından sonra ortadan kesilmeden saklanmalıdır " * 2
    for _ in range(35):
        th.record(long_msg, long_msg, {"valence": 0.4, "depth": 0.6})
    assert len(str(th.memories[-1]["user"])) > 200
    assert th.identity_drift <= 0.95
    assert th.core_facts["kullanici_adi"] == "Mehmet"  # core facts survive rolling window


def test_embodied_ctrl_stripped_from_stream_and_applied(tmp_path: Path):
    bk = _StrongFakeBackend()
    mind = SomaMind(data_dir=tmp_path, max_neurons=200, backend=bk, default_model=bk.model)
    mind.update_runtime_settings({"tts_enabled": False})

    streamed_tokens: list[str] = []
    streamed_sentences: list[str] = []

    async def on_tok(t: str) -> None:
        streamed_tokens.append(t)

    async def on_sent(s: str) -> None:
        streamed_sentences.append(s)

    res = asyncio.run(mind.chat_stream("Merhaba adım Mehmet", on_token=on_tok, on_sentence=on_sent))
    assert "SOMA_CTRL" not in res["reply"]
    assert "SOMA_CTRL" not in "".join(streamed_tokens)
    assert "SOMA_CTRL" not in "".join(streamed_sentences)
    assert res["motor_cue"]["smile"] == 0.32
    assert res["motor_cue"]["brow"] == 3.5
    assert res["motor_cue"]["tts_rate_delta"] == -6.0
    assert mind.theseus.core_facts.get("kullanici_adi") == "Mehmet"
    assert len(mind.theseus.private_journal) == 1
    assert mind.embodied_ctrl_turns == 1
    # Proprioception told the model that TTS is currently off
    sys_prompt = bk.last_messages[0]["content"]
    assert "Kapalı" in sys_prompt


def test_self_audit_strong_only_and_export_chat_endpoints(tmp_path: Path):
    # 1. Local Ollama backend is gated off from Self-Audit
    app_ollama = create_app(data_dir=tmp_path / "ol", max_neurons=150, backend=_LocalOllamaFakeBackend())
    with TestClient(app_ollama) as client:
        r_block = client.post("/api/self_audit")
        assert r_block.status_code == 200
        assert r_block.json()["ok"] is False

    # 2. Strong (non-Ollama) backend runs Self-Audit, saves roadmap, and exports chat .md
    app_strong = create_app(data_dir=tmp_path / "st", max_neurons=150, backend=_StrongFakeBackend())
    with TestClient(app_strong) as client:
        r_chat = client.post("/api/chat", json={"message": "Merhaba ben Mehmet"})
        assert r_chat.status_code == 200
        assert "SOMA_CTRL" not in r_chat.json()["reply"]

        r_exp = client.post("/api/export_chat", json={"messages": [{"role": "Kullanıcı", "text": "Merhaba"}]})
        assert r_exp.status_code == 200
        exp_data = r_exp.json()
        assert exp_data["ok"] is True
        assert Path(exp_data["path"]).is_file()
        assert "Merhaba" in Path(exp_data["path"]).read_text(encoding="utf-8")

        r_aud = client.post("/api/self_audit")
        assert r_aud.status_code == 200
        aud_data = r_aud.json()
        assert aud_data["ok"] is True
        assert Path(aud_data["path"]).is_file()
        assert "Kuzey Yıldızı" in aud_data["report_md"]

        r_latest = client.get("/api/self_audit/latest")
        assert r_latest.status_code == 200
        assert r_latest.json()["ok"] is True
        assert r_latest.json()["strong_backend"] is True

        # Optional auto-audit toggle persists via /api/settings
        r_set = client.post("/api/settings", json={"auto_audit_enabled": True, "auto_audit_every_turns": 15})
        assert r_set.status_code == 200
        assert r_set.json()["settings"]["auto_audit_enabled"] is True
        assert r_set.json()["settings"]["auto_audit_every_turns"] == 15


def test_openrouter_retries_when_reasoning_eats_content(monkeypatch):
    from soma.backends.openrouter import OpenRouterBackend

    calls: list[dict] = []

    class _FakeResp:
        def __init__(self, lines: list[str]) -> None:
            self.status_code = 200
            self._lines = lines

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aiter_lines(self):
            for ln in self._lines:
                yield ln

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, method, url, headers=None, json=None):
            calls.append(dict(json or {}))
            if len(calls) == 1:
                return _FakeResp([
                    'data: {"choices":[{"delta":{"reasoning":"Uzun iç düşünme..."}}]}',
                    "data: [DONE]",
                ])
            return _FakeResp([
                'data: {"choices":[{"delta":{"content":"Gerçek öz-denetim raporu."}}]}',
                "data: [DONE]",
            ])

    import soma.backends.openrouter as or_mod
    monkeypatch.setattr(or_mod.httpx, "AsyncClient", _FakeClient)

    bk = OpenRouterBackend(api_key="sk-test", default_model="baidu/ernie-5.5-flash-preview:free", max_tokens=1020)
    out = asyncio.run(bk.chat_stream([{"role": "user", "content": "test"}]))
    assert out == "Gerçek öz-denetim raporu."
    assert len(calls) == 2
    assert calls[1].get("reasoning") == {"effort": "minimal", "exclude": True}
    assert calls[1].get("max_tokens") == 2048


def test_openrouter_resets_think_stripper_across_fallback(monkeypatch):
    from soma.backends.openrouter import OpenRouterBackend

    calls: list[dict] = []

    class _FakeResp:
        def __init__(self, lines: list[str]) -> None:
            self.status_code = 200
            self._lines = lines

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aiter_lines(self):
            for ln in self._lines:
                yield ln

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, method, url, headers=None, json=None):
            calls.append(dict(json or {}))
            mdl = (json or {}).get("model")
            if mdl != "openrouter/free":
                # Emit unclosed <think> on both initial try and reasoning retry
                return _FakeResp([
                    'data: {"choices":[{"delta":{"content":"<think>uzun düşünce ama kapanmadı..."}}]}',
                    "data: [DONE]",
                ])
            return _FakeResp([
                'data: {"choices":[{"delta":{"content":"Fallback raporu temiz geldi."}}]}',
                "data: [DONE]",
            ])

    import soma.backends.openrouter as or_mod
    monkeypatch.setattr(or_mod.httpx, "AsyncClient", _FakeClient)

    bk = OpenRouterBackend(api_key="sk-test", default_model="baidu/ernie-5.5-flash-preview:free", max_tokens=1020)
    out = asyncio.run(bk.chat_stream([{"role": "user", "content": "test"}]))
    assert out == "Fallback raporu temiz geldi."
    assert len(calls) == 3
    assert calls[2].get("model") == "openrouter/free"



def test_cortical_rebalance_tts_and_concept_activity(tmp_path: Path):
    from soma.brain import SomaBrain
    from soma.connectome import load_connectome

    conn = load_connectome(tmp_path, max_neurons=300)
    b_on = SomaBrain(conn)
    b_off = SomaBrain(conn)
    for _ in range(4):
        t_on = b_on.step({"valence": 0.2, "arousal": 0.4, "novelty": 0.6, "silence": 0.0, "warmth": 0.6, "depth": 0.8, "tts_enabled": 1.0})
        t_off = b_off.step({"valence": 0.2, "arousal": 0.4, "novelty": 0.6, "silence": 0.0, "warmth": 0.6, "depth": 0.8, "tts_enabled": 0.0})
    assert t_off.cortex_activity["prosody_expression"] < t_on.cortex_activity["prosody_expression"]
    assert t_on.cortex_activity["concept_reservoir"] > 0.25


def test_two_way_ctrl_valence_depth_and_audit_8192_budget(tmp_path: Path):
    bk = _StrongFakeBackend(
        reply_chunks=[
            "Bu gece düşündüğüm şeylerin bir ağırlığı var. ",
            '[[SOMA_CTRL:{"valence":0.65,"depth":0.9,"smile":0.2}]]',
        ]
    )
    bk.max_tokens = 1020
    observed_max: list[int] = []
    orig_stream = bk.chat_stream

    async def spy_stream(messages, on_token=None):
        observed_max.append(bk.max_tokens)
        return await orig_stream(messages, on_token=on_token)

    bk.chat_stream = spy_stream
    mind = SomaMind(data_dir=tmp_path, max_neurons=200, backend=bk, default_model=bk.model)
    asyncio.run(mind.chat("Bugün nasıl gidiyor?"))
    last_mem = mind.theseus.memories[-1]
    assert last_mem["valence"] == 0.65
    assert last_mem["depth"] > 0.6

    res = asyncio.run(mind.run_self_audit(force=True))
    assert res["ok"] is True
    assert observed_max[-1] == 8192
    assert bk.max_tokens == 1020


def test_homeostasis_couples_neurochemistry_and_session_fatigue():
    from soma.engines.homeostasis import HomeostasisEngine
    from soma.schemas import NeuralTelemetry

    hm = HomeostasisEngine()
    tel = NeuralTelemetry(
        tick=10,
        firing_rate=0.25,
        sensory_activity=0.4,
        inter_activity=0.35,
        motor_activity=0.3,
        fly_decay_pct=15.0,
        neurotransmitters={"dopamine": 0.78, "serotonin": 0.82, "gaba": 0.4, "acetylcholine": 0.5},
    )
    for _ in range(5):
        st, _face = hm.update(tel, idle_seconds=30.0, valence=0.1, turn_count=50)
    assert st.pleasure > 0.15
    assert st.fatigue > 0.05


def test_theseus_auto_extracts_facts_with_source_and_persists_history(tmp_path: Path):
    bk = _StrongFakeBackend(reply_chunks=["Memnun oldum Mehmet."])
    m1 = SomaMind(data_dir=tmp_path, max_neurons=150, backend=bk, default_model=bk.model)
    asyncio.run(m1.chat("Benim adım Mehmet ve 23 Mayıs 1999 doğdum"))
    assert m1.theseus.core_facts.get("kullanici_adi") == "Mehmet"
    assert m1.theseus.core_facts.get("dogum_tarihi") == "23 Mayıs 1999"
    assert m1.theseus.core_fact_sources.get("kullanici_adi") == 1

    # Simulate restart: new SomaMind instance restores history from disk
    m2 = SomaMind(data_dir=tmp_path, max_neurons=150, backend=bk, default_model=bk.model)
    assert len(m2.history) == 2
    assert "Mehmet" in m2.history[0]["content"]


def test_openrouter_prompt_caching_and_reasoning_effort(monkeypatch):
    from soma.backends.openrouter import OpenRouterBackend

    sent_payloads: list[dict] = []

    class _FakeResp:
        status_code = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aiter_lines(self):
            yield 'data: {"choices":[{"delta":{"content":"Önbellekli yanıt."}}]}'
            yield "data: [DONE]"

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, method, url, headers=None, json=None):
            sent_payloads.append(dict(json or {}))
            return _FakeResp()

    import soma.backends.openrouter as or_mod
    monkeypatch.setattr(or_mod.httpx, "AsyncClient", _FakeClient)

    bk = OpenRouterBackend(api_key="sk-test", default_model="anthropic/claude-fable-5.2")
    long_sys = "SOMA sistem kimliği. " * 40
    out = asyncio.run(
        bk.chat_stream(
            [{"role": "system", "content": long_sys}, {"role": "user", "content": "test"}],
            reasoning_effort="low",
        )
    )
    assert out == "Önbellekli yanıt."
    sys_msg = sent_payloads[0]["messages"][0]
    assert isinstance(sys_msg["content"], list)
    assert sys_msg["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert sent_payloads[0]["reasoning"] == {"effort": "low"}


def test_self_audit_zero_token_probes_and_delta_prompt(tmp_path: Path):
    bk = _StrongFakeBackend()
    mind = SomaMind(data_dir=tmp_path, max_neurons=150, backend=bk, default_model=bk.model)
    asyncio.run(mind.chat("Benim adım Mehmet"))
    diag = mind.self_audit.collect_diagnostics(mind)
    assert diag["probes"]["memory"]["status"] == "PASS"
    assert diag["probes"]["turkish_affect"]["status"] == "PASS"
    assert diag["probes"]["homeostasis"]["status"] == "PASS"
    msgs = mind.self_audit.build_audit_messages(mind, diag)
    assert "0-TOKEN PROBES:" in msgs[1]["content"]
    assert "Delta-Only" in msgs[0]["content"]


def test_homeostasis_10hz_fatigue_no_saturation_and_recovers():
    from soma.engines.homeostasis import HomeostasisEngine
    from soma.schemas import NeuralTelemetry

    hm = HomeostasisEngine()
    tel = NeuralTelemetry(
        tick=100,
        firing_rate=0.25,
        sensory_activity=0.4,
        inter_activity=0.35,
        motor_activity=0.3,
        fly_decay_pct=15.0,
        neurotransmitters={"dopamine": 0.70, "serotonin": 0.78, "gaba": 0.4, "acetylcholine": 0.5},
    )
    for _ in range(100):
        st, _face = hm.update(tel, idle_seconds=10.0, valence=0.1, turn_count=50)
    assert 0.05 < st.fatigue < 0.70

    for _ in range(30):
        st_rest, _face = hm.update(tel, idle_seconds=2000.0, valence=0.1, turn_count=50)
    assert st_rest.fatigue < st.fatigue


def test_theseus_backfills_legacy_memories_and_private_turn_sync(tmp_path: Path):
    import json

    state_file = tmp_path / "soma_state.json"
    state_file.write_text(
        json.dumps(
            {
                "turn_count": 47,
                "memories": [
                    {
                        "turn": 41,
                        "user": "mehmet benim adım. 1999 23 mayısta doğdum",
                        "reply": "Mehmet. 23 Mayıs 1999.",
                        "valence": 0.0,
                        "depth": 0.15,
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    th = TheseusEngine(state_file)
    assert th.core_facts.get("kullanici_adi") == "Mehmet"
    assert th.core_facts.get("dogum_tarihi") == "1999 23 mayısta"
    assert th.core_fact_sources.get("kullanici_adi") == 41

    # Private thought emitted during turn 1 gets turn == 1 (synced with theseus.turn_count)
    bk = _StrongFakeBackend()
    mind = SomaMind(data_dir=tmp_path / "m", max_neurons=150, backend=bk, default_model=bk.model)
    asyncio.run(mind.chat("Merhaba"))
    assert mind.theseus.turn_count == 1
    assert mind.theseus.private_journal[-1]["turn"] == 1
