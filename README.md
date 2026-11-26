# Virtually Conscious Artificial Intelligence Program

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Soma Mind** is a model-agnostic, persistent living neural mind and cognitive mirror. Its neural dynamics, long-term memory, interoception, and self-monitoring run locally in Python (`0-token` cognitive core), while any LLM backend only acts as the language cortex.

---

## Cognitive Architecture

```text
[User / Mic / Camera / Desktop Context]
                 │
                 ▼
┌────────────────────────────────────────────────────────────────┐
│ 1. Neural Substrate — FlyWire 166.7K LIF                       │
│    • 166,700 Leaky Integrate-and-Fire neurons across 6 cortices│
│    • 5 neurotransmitters + vectorized 3-factor STDP plasticity │
│    • Bidirectional engram associations + SQLite FTS5 BM25      │
└────────────────┬───────────────────────────────────────────────┘
                 ▼
┌────────────────────────────────────────────────────────────────┐
│ 2. Zero-Token Cognitive & Philosophical Engines                │
│    • AST (Attention Schema Theory): pre/post-turn error & sync │
│    • GWT (Global Workspace Theory): top-3 salient signal gate  │
│    • Active Inference (FEP): epistemic uncertainty & curiosity │
│    • Mortal Interoception: physiological & hardware vitality   │
│    • HOT Mirror: Higher-Order Thought self-audit & reflection  │
└────────────────┬───────────────────────────────────────────────┘
                 ▼
┌────────────────────────────────────────────────────────────────┐
│ 3. Swappable Language Cortex (LLM Backends)                    │
│    • Ollama · OpenRouter · Gemini CLI · Antigravity · Custom   │
└────────────────┬───────────────────────────────────────────────┘
                 ▼
┌────────────────────────────────────────────────────────────────┐
│ 4. Embodied UI & Telemetry                                     │
│    • 3D WebGL Portrait + Lip-Sync + Thought Microscope         │
│    • Observatory MRI (/observatory): live brain & engine scan  │
└────────────────────────────────────────────────────────────────┘
```

---

## Quick Start

### Option 1: Download & Run without Python (Windows `.zip`)

1. Download **`SomaMind-Windows-x64.zip`** from the [Releases](../../releases) page.
2. Extract the archive to a folder of your choice.
3. Run **`SomaMind.exe`** — it starts the local server on `http://127.0.0.1:8090`, creates `data/` beside the executable, and opens the UI in your browser.

### Option 2: Run from Source

```bash
git clone https://github.com/sniplayergamer-hash/virtually-conscious-ai-program.git
cd soma_mind
pip install -r requirements.txt
python soma_standalone.py
```

Or run the FastAPI server directly:

```bash
uvicorn soma.server:app --host 127.0.0.1 --port 8090
```

On Windows, you can also launch via `Start-SomaMind.bat` (`soma_app.py`).

Run the test suite:

```bash
pytest -q tests/
```

---

## Supported Backends

Select a backend in the UI settings or via environment variables (`.env`):

| Backend | ID | Configuration |
| :--- | :--- | :--- |
| **Ollama (Local)** | `ollama` | Default (`http://localhost:11434`, e.g. `gemma3:4b`) |
| **OpenRouter** | `openrouter` | Set `OPENROUTER_API_KEY` or configure in UI |
| **Gemini CLI** | `gemini` | Uses installed `gemini` CLI preset |
| **Custom CLI** | `custom` / `cli` | Set `SOMA_CLI_CMD` or command in UI |

Environment override: `SOMA_BACKEND=ollama|openrouter|gemini|custom`.

---

## License

Released under the [MIT License](LICENSE).

---

## Türkçe Özet

**Soma Mind**, seçtiğiniz dil modelinden bağımsız olarak yerel yaşayan bir sinirsel zihin ve bilişsel aynadır. **FlyWire 166.7K LIF** nöral çekirdeği, **GWT**, **AST**, **Active Inference**, **Mortal Interoception** ve **HOT Mirror** motorları sıfır-token yerelde çalışır; **Thought Microscope** ve **Observatory MRI** (`/observatory`) ile canlı izlenebilir. Windows'ta Python kurmadan `SomaMind-Windows-x64.zip` içindeki `SomaMind.exe` dosyasını çalıştırabilir veya kaynak koddan `python soma_standalone.py` ile başlatabilirsiniz.
