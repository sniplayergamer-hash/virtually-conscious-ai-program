"""Behavioural tests for the pluggable LLM backends (no network, no GPU)."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from soma.backends import create_backend, load_saved, save_settings
from soma.backends.base import AbstractLLMBackend, ThinkStripper
from soma.backends.cli_agent import CLIAgentBackend, flatten_messages, PRESETS
from soma.mind import SomaMind
from soma.server import create_app


class FakeBackend(AbstractLLMBackend):
    kind = "fake"
    label = "Fake"

    def __init__(self, chunks=None, error=None):
        super().__init__("fake-1")
        self.chunks = chunks or []
        self.error = error
        self.seen = None

    async def chat_stream(self, messages, on_token=None):
        self.seen = messages
        if self.error:
            raise RuntimeError(self.error)
        for c in self.chunks:
            if on_token:
                await on_token(c)
        return "".join(self.chunks).strip()

    async def list_models(self):
        return ["fake-1", "fake-2"]


def _mind(tmp_path: Path, backend) -> SomaMind:
    return SomaMind(data_dir=tmp_path, max_neurons=100, backend=backend)


def test_think_stripper_handles_split_tags():
    s = ThinkStripper()
    out = "".join(s.feed(p) for p in ["Mer", "haba <thi", "nk>gizli dü", "şünce</th", "ink> dünya", "!"]) + s.flush()
    assert out == "Merhaba  dünya!"


def test_chat_streams_sentences_and_marks_ok(tmp_path):
    bk = FakeBackend(["Merhaba dostum. ", "Nasılsın? ", "İyiyim"])
    mind = _mind(tmp_path, bk)
    sentences, tokens = [], []

    async def on_s(x): sentences.append(x)
    async def on_t(x): tokens.append(x)

    res = asyncio.run(mind.chat_stream("selam", on_token=on_t, on_sentence=on_s))
    assert res["llm_ok"] is True and res["llm_error"] == ""
    assert res["reply"] == "Merhaba dostum. Nasılsın? İyiyim"
    assert sentences == ["Merhaba dostum.", "Nasılsın?", "İyiyim"]
    assert "".join(tokens) == "Merhaba dostum. Nasılsın? İyiyim"
    assert bk.seen[0]["role"] == "system" and bk.seen[-1] == {"role": "user", "content": "selam"}


def test_backend_error_is_reported_not_hidden(tmp_path):
    mind = _mind(tmp_path, FakeBackend(error="kota doldu"))
    res = asyncio.run(mind.chat_stream("selam"))
    assert res["llm_ok"] is False
    assert "kota doldu" in res["llm_error"]
    assert res["reply"]  # in-character fallback still shown


def test_set_backend_hot_swap_keeps_history(tmp_path):
    mind = _mind(tmp_path, FakeBackend(["bir. "]))
    asyncio.run(mind.chat_stream("ilk"))
    mind.set_backend(FakeBackend(["iki. "]), model="fake-2")
    assert mind.model == "fake-2" and len(mind.history) == 2
    assert asyncio.run(mind.chat_stream("ikinci"))["reply"] == "iki."


def test_cli_agent_stdin_roundtrip():
    code = "import sys; print('YANIT:' + sys.stdin.read().split('[SOMA]')[0].strip().splitlines()[-1])"
    bk = CLIAgentBackend([sys.executable, "-c", code], use_stdin=True)
    got = []

    async def on_t(x): got.append(x)

    out = asyncio.run(bk.chat_stream([{"role": "user", "content": "ömür türkçe"}], on_token=on_t))
    assert out == "YANIT:ömür türkçe"
    assert "".join(got).strip() == out


def test_cli_agent_prompt_placeholder_and_failure():
    echo = CLIAgentBackend([sys.executable, "-c", "import sys; print(sys.argv[1][-6:])", "{prompt}"], use_stdin=False)
    assert asyncio.run(echo.chat_stream([{"role": "user", "content": "x"}])) == "[SOMA]"
    bad = CLIAgentBackend([sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(3)"])
    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(bad.chat_stream([{"role": "user", "content": "x"}]))
    missing = CLIAgentBackend(["definitely_not_a_cli_xyz"])
    with pytest.raises(RuntimeError, match="bulunamadı"):
        asyncio.run(missing.chat_stream([{"role": "user", "content": "x"}]))


def test_flatten_and_factory(tmp_path):
    assert flatten_messages([{"role": "user", "content": "a"}]).endswith("[SOMA]")
    assert create_backend("gemini").kind == "cli" and create_backend("antigravity").label.startswith("Antigravity")
    assert create_backend("openrouter", api_key="k").api_key == "k"
    with pytest.raises(ValueError):
        create_backend("nope")
    save_settings(tmp_path, {"kind": "gemini"})
    assert load_saved(tmp_path) == {"kind": "gemini"}


def test_antigravity_prefers_known_good_model():
    bk = create_backend("antigravity")
    assert bk.preferred_models[:1] == ["gemini-4-neon-high"]
    assert bk.pick_model(["gemini-4-argon-low", "gemini-4-neon-high", "gemini-4-neon-xhigh"]) == "gemini-4-neon-high"
    # preferred model missing -> falls back to the first available
    assert bk.pick_model(["gemini-4-argon-low", "gpt-oss-120b-medium"]) == "gemini-4-argon-low"


def test_flatten_messages_truncates_long_prompts():
    msgs = [{"role": "system", "content": "S" * 500}]
    msgs += [{"role": "user", "content": "u" * 1000} for _ in range(50)]
    text = flatten_messages(msgs, max_chars=2000)
    assert len(text) <= 2000
    assert text.startswith("[SİSTEM]")
    assert text.endswith("[SOMA]")
    assert "kısaltıldı" in text
    # without a cap the prompt is untouched
    assert flatten_messages([{"role": "user", "content": "a"}]).endswith("[SOMA]")


def test_api_backend_endpoints(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("SOMA_BACKEND", raising=False)
    monkeypatch.delenv("SOMA_CLI_CMD", raising=False)
    app = create_app(data_dir=tmp_path, max_neurons=100)
    with TestClient(app) as c:
        info = c.get("/api/backend").json()
        assert info["kind"] == "ollama" and {k["id"] for k in info["kinds"]} >= {"ollama", "openrouter", "gemini", "antigravity", "custom"}
        assert c.post("/api/backend", json={"kind": "openrouter"}).status_code == 400  # key required
        assert c.post("/api/backend", json={"kind": "custom"}).status_code == 400      # command required
        ok = c.post("/api/backend", json={"kind": "custom", "command": f'"{sys.executable}" -c "print(1)"'})
        assert ok.status_code == 200 and ok.json()["kind"] == "custom"
        assert load_saved(tmp_path)["kind"] == "custom"
    # persisted choice is restored on next start
    with TestClient(create_app(data_dir=tmp_path, max_neurons=100)) as c2:
        assert c2.get("/api/backend").json()["kind"] == "custom"
