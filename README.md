# Long-term memory for AI assistants

A memory system you can plug into your own chatbot or agent. It remembers past conversations, notices which moments matter, and hands the most relevant ones back to your model before it answers. Everything runs on your own computer: the memories, the search and the embedding model never leave your machine.

New to this? Read [INTEGRATION.md](INTEGRATION.md). It walks you through setup and your first working agent, step by step, with no prior experience assumed.

## What it does

- **Remembers every exchange.** Each message and reply is saved to an append-only log, so nothing is lost.
- **Keeps the moments that matter.** An emotion and topic detector scores each exchange. Life events, family, projects, big wins, hard days and moments of closeness score higher and are saved as highlights.
- **Finds memories by meaning.** Each memory is turned into a vector by a local embedding model, so a search for "my sister's big day" can find "she graduates on Saturday".
- **Gives your model a ready-made memory block.** One call formats the best matches as short labeled lines you paste into the system prompt.
- **Lets the user pin facts.** "Remember that I prefer short answers" can be stored as a high-priority note.
- **Optional emotional continuity.** The assistant can keep a small private mood state between sessions and update it at the end of a reply.
- **Optional learning memory engine (Luxdona).** A second, more advanced store with a spiking neural network reranker that keeps learning which memories are useful, background consolidation, and document sampling from a reference folder.

## What's in this folder

| File | What it is |
|---|---|
| `memory_core.py` | The main memory system. Start here. |
| `luxdona.py` | The advanced memory engine (optional). |
| `luxdona_nuance.py` | A copy of the memory core that Luxdona loads its embedder and detectors from. |
| `luxdona_bridge.py` | Connects Luxdona to the spiking reranker. |
| `spiking_eprop.py` | The spiking neural network that learns to rerank recall results. |
| `document_index.py` | Indexes a folder of documents for Luxdona to sample and search. |
| `memory_search.py` | A small search helper over the memory log. |
| `context_timestamps.py` | Adds readable "when" labels to search results. |
| `image_events.py` | Stores the assistant's reactions to images the user shares. |
| `gpu_embedder.py` | Optional GPU embedding for one specific setup (see below). |

## Requirements

- Python 3.10 or newer
- `numpy`
- `llama-cpp-python`, to run the local embedding model
- `hnswlib` (optional but recommended), for fast vector search. Without it, search still works, only slower.
- A BGE embedding model in GGUF format, for example `bge-small-en-v1.5-f16.gguf` (about 67 MB) or `bge-large-en-v1.5-q4_k_m.gguf` (about 208 MB) from Hugging Face. [INTEGRATION.md](INTEGRATION.md) shows where to get one.

## Quick start

```
my-project/
├── memory/                 the .py files from this repository
├── weights/                put the .gguf embedding model here
├── databases-and-json/     created for you the first time it runs
└── my_agent.py             your own code
```

```bash
pip install numpy llama-cpp-python hnswlib
```

```python
import sys
sys.path.insert(0, "memory")
import memory_core

memory = memory_core.create_enhanced_memory()

# Before your model answers: find what's relevant
results = memory.recall("How did the interview go?", top_k=5)
memory_block = memory.format_recall_block(results)
# ...put memory_block in your system prompt and call your model...

# After it answers: save the exchange
memory.remember("How did the interview go?", "It went well, they asked about my last project.")

memory.shutdown()  # once, when your program exits
```

The full walkthrough, including a complete working agent, is in [INTEGRATION.md](INTEGRATION.md).

## Settings

All settings are optional environment variables.

| Setting | What it does | Default |
|---|---|---|
| `LOCAL_EMBED_MODEL` | Full path to your .gguf embedding model. Needed if the file isn't in `weights/` or has a different name from the three listed in INTEGRATION.md | looks in `weights/` |
| `MEMORY_TIMEZONE` | Time zone for timestamps, like `America/Chicago` or `Europe/London` | `UTC` |
| `MEMORY_FAMILY_NAMES` | Comma-separated names to count as family, like `name1,name2` | none |
| `MEMORY_PROJECT_NAMES` | Comma-separated project names to count as projects | none |
| `LUXDONA_EMBED_MODEL` | Embedding model path for Luxdona's own fallback search | auto-detected |
| `LUXDONA_ENTROPY_ROOT` | Folder of documents Luxdona samples in the background | `../reference-library` |
| `LUXDONA_BELOW_INTERVAL` | Seconds between Luxdona's background consolidation passes | `8.0` |
| `LUXDONA_INSIGHT_INTERVAL` | Seconds between Luxdona's insight summaries | `3600` |

Luxdona can also talk to a model provider directly (Anthropic, OpenAI, Gemini, xAI, DeepSeek, Qwen, Ollama, llama.cpp or any OpenAI-compatible server). Those adapters read the provider's usual API key variable, such as `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`. The default adapter is `memory`, which sends nothing anywhere.

## Where your data goes

Everything is stored as plain files in `databases-and-json/`, next to your code folder:

- `memory_river.jsonl`: every exchange, one per line
- `memory_highlights.db`: the scored highlights and pinned notes (SQLite)
- `memory_vectors.hnsw`: the vector search index
- `<name>_affective.json`: the optional mood state
- `luxdona/`: Luxdona's own database and index, if you use it

To start fresh, stop your program and delete that folder. Back it up like any other personal data.

## Not included

These optional add-ons from the original setup aren't part of this repository. The code runs without them and skips them when they're missing:

- the studio app (`gpu_embedder.py` checks for it on port 7865)
- the A35 sensor bridge
- the avatar / VRM layer
- the `luxumbravol`, `luxumbrachronos` and `luxvox` bridges that `luxdona.connect()` and `luxdona.autoconnect()` can attach

`gpu_embedder.py` is written for one specific machine (it needs `nvidia-smi` and a `llama-server` binary in a set folder). Most people should leave it out and use the default CPU embedder.

## License

Apache License 2.0.
