# How to add this memory to your own agent

This guide assumes you've never done anything like this before. Follow the steps in order and you'll end up with a small chat program that remembers what you tell it, even after you close it and open it again.

## What you're building

Your AI model (Claude, GPT, a local model, anything) has no memory of its own. Every time you send it a message, it starts from zero. This memory system fixes that with a simple routine that runs on every message:

1. **Before** the model answers, look up memories related to what the user just said.
2. Paste those memories into the model's instructions (the "system prompt").
3. Let the model answer.
4. **After** it answers, save the exchange so it can be found next time.

That's the whole idea. The rest of this guide is setup.

## Step 1: Install Python

You need Python 3.10 or newer.

- **Windows:** download it from python.org. On the first screen of the installer, tick **Add python.exe to PATH**, then click Install.
- **Mac:** download it from python.org and run the installer.
- **Linux:** you probably have it already.

To check, open a terminal (on Windows, search for "Command Prompt" or "PowerShell"; on Mac, open "Terminal") and type:

```bash
python --version
```

If it says `Python 3.10` or higher, you're set. On Mac and Linux, if `python` isn't found, use `python3` everywhere this guide says `python`.

## Step 2: Make your project folder

Make a folder anywhere, for example on your desktop, called `my-project`. Inside it, make two more folders, `memory` and `weights`. Copy all the `.py` files from this repository into `memory`.

It should look like this:

```
my-project/
├── memory/
│   ├── memory_core.py
│   ├── luxdona.py
│   └── ...the other .py files
└── weights/
    (empty for now)
```

A third folder, `databases-and-json`, will appear by itself the first time you run your agent. That's where your memories are kept.

## Step 3: Install the packages

In your terminal, go into your project folder. If it's on your desktop:

```bash
cd Desktop/my-project
```

It's a good habit to give each project its own "virtual environment", so its packages don't clash with anything else on your computer:

```bash
python -m venv .venv
```

Then switch it on. You do this every time you open a new terminal to work on the project.

- Windows: `.venv\Scripts\activate`
- Mac or Linux: `source .venv/bin/activate`

You'll see `(.venv)` at the start of the line when it's on. Now install the packages:

```bash
pip install numpy llama-cpp-python hnswlib
```

What each one is for:

- `numpy` does the math.
- `llama-cpp-python` runs the embedding model, the small AI that turns text into numbers so memories can be found by meaning.
- `hnswlib` makes searching fast. It's optional: if it won't install, run `pip install numpy llama-cpp-python` instead and everything still works, just slower once you have lots of memories.

If this step fails with an error about a compiler, see Troubleshooting at the end.

## Step 4: Download the embedding model

The memory system needs a BGE embedding model in GGUF format. The small one is a good start: it's about 67 MB and runs fine on any computer.

1. Go to https://huggingface.co/CompendiumLabs/bge-small-en-v1.5-gguf and open **Files and versions**.
2. Download `bge-small-en-v1.5-f16.gguf`.
3. Put it in your `weights` folder.

The memory system looks in `weights` for one of these exact file names:

- `bge-small-en-v1.5-f16.gguf` (small, recommended to start)
- `bge-large-en.Q4_K_M.gguf`
- `bge-large-en-v1.5-q4_k_m.gguf` (larger and a bit better at finding the right memory, about 208 MB, from https://huggingface.co/CompendiumLabs/bge-large-en-v1.5-gguf)

If your file has any other name, or lives somewhere else, tell the memory system where it is with the `LOCAL_EMBED_MODEL` setting (see Step 7).

Pick one model and stick with it. Switching models later means the memories you already saved can't be found by meaning any more, because each model turns text into numbers differently. They stay in the log, but search won't see them.

## Step 5: Make your agent

In `my-project`, make a file called `my_agent.py` and paste this in:

```python
import sys
from pathlib import Path

# Let Python find the memory code in the "memory" folder
sys.path.insert(0, str(Path(__file__).resolve().parent / "memory"))
import memory_core

# Open (or create) the memory. This loads the embedding model, so it takes a few seconds.
memory = memory_core.create_enhanced_memory()


def build_system_prompt(user_text):
    """Collect what the model should know before it answers."""
    # Memories related to what the user just said
    results = memory.recall(user_text, top_k=5)
    memories = memory.format_recall_block(results) or "(nothing yet)"

    # The last few exchanges, so the model can follow the conversation
    recent = memory.get_session_history(token_limit=850) or "(this is the first message)"

    return (
        "You are a helpful assistant with a long-term memory.\n\n"
        "Things you remember that may be relevant:\n"
        f"{memories}\n\n"
        "The conversation so far:\n"
        f"{recent}"
    )


def ask_model(system_prompt, user_text):
    """Send the message to your AI model and return its reply.

    This test version just echoes, so you can check the memory works
    before connecting a real model. Step 6 shows how to replace it.
    """
    return f"(test reply) You said: {user_text}"


def main():
    print("Type a message and press Enter. Type quit to stop.")
    print("Start a message with 'remember:' to pin a fact.\n")
    try:
        while True:
            user_text = input("You: ").strip()
            if not user_text:
                continue
            if user_text.lower() == "quit":
                break

            # Pinned facts are listed first whenever a search finds them
            if user_text.lower().startswith("remember:"):
                fact = user_text.split(":", 1)[1].strip()
                memory.add_user_memory(fact, priority=9)
                print("Assistant: Got it.\n")
                continue

            system_prompt = build_system_prompt(user_text)   # 1. look up memories
            reply = ask_model(system_prompt, user_text)      # 2. let the model answer
            print(f"Assistant: {reply}\n")
            memory.remember(user_text, reply, source="chat")  # 3. save the exchange
    finally:
        memory.shutdown()  # saves everything cleanly


if __name__ == "__main__":
    main()
```

Run it:

```bash
python my_agent.py
```

Type a few messages, then `quit`. Run it again and type something related to what you said before. You won't see the memory in the test replies yet, but it's there: the next step connects a real model that reads it.

If you'd like to see what the model will be given, add `print(system_prompt)` on the line after `system_prompt = build_system_prompt(user_text)`. The memory lines look like this:

```
[FAMILY | joy | 2026-12-01] User: My sister graduates on Saturday! | AI: That's wonderful news...
[USER-MARKED | Priority 9] I prefer short answers
[RECENT 2026-12-01T14:05] User: ... | AI: ...
```

The label says what kind of memory it is (family, work, health, projects and so on), how it felt, and when it happened.

## Step 6: Connect a real model

Replace the `ask_model` function with one that calls your model. Here's the version for Claude.

First, install Anthropic's package and set your API key (you get one at console.anthropic.com):

```bash
pip install anthropic
```

- Windows Command Prompt: `set ANTHROPIC_API_KEY=your-key-here`
- Windows PowerShell: `$env:ANTHROPIC_API_KEY="your-key-here"`
- Mac or Linux: `export ANTHROPIC_API_KEY=your-key-here`

Then, near the top of `my_agent.py`, under `import memory_core`, add:

```python
import anthropic
client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
CLAUDE_MODEL = "put-a-model-id-here"  # pick one from Anthropic's models page in their docs
```

And replace `ask_model` with:

```python
def ask_model(system_prompt, user_text):
    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=16000,
        system=system_prompt,
        messages=[{"role": "user", "content": user_text}],
    )
    if response.stop_reason == "refusal":
        return "Sorry, I can't help with that one."
    return "".join(block.text for block in response.content if block.type == "text")
```

Using a different model? Keep the same shape: take `system_prompt` and `user_text`, send them to your model, and return its reply as text. The memory code doesn't care which model you use.

## Step 7: Settings you might want

Settings are environment variables. Set them in the terminal before you run your agent, the same way you set the API key (`set NAME=value` in Command Prompt, `$env:NAME="value"` in PowerShell, `export NAME=value` on Mac and Linux).

| Setting | When to use it | Example |
|---|---|---|
| `MEMORY_TIMEZONE` | So "when it happened" is in your local time instead of UTC | `America/Chicago` |
| `LOCAL_EMBED_MODEL` | Your model file has a different name or isn't in `weights` | `C:\models\my-bge.gguf` |
| `MEMORY_FAMILY_NAMES` | So a line that only mentions a family member by name still counts as a family moment | `name1,name2` |
| `MEMORY_PROJECT_NAMES` | Same, for the names of your projects | `project1,project2` |

## Optional: give the assistant a mood that carries over

The memory can also keep a small private emotional state for the assistant: how it's feeling, what it's thinking about, and what matters to it. It's saved between sessions, and the model can update it at the end of a reply. This is entirely optional.

To add it, put this under `memory = memory_core.create_enhanced_memory()`:

```python
mood = memory_core.AffectiveState(memory.config_dir, "assistant")
```

At the end of `build_system_prompt`, before `return`, add the mood instructions to the prompt:

```python
    mood_block = memory_core.AFFECTIVE_INSTRUCTION.format(
        affective_context=mood.format_context() or "No saved state yet."
    )
```

and change the `return` so it ends with `+ "\n\n" + mood_block`.

The model may then end a reply with a line like `[UPDATE_AFFECTIVE: v=0.6 | a=0.4 | p=curious | last="..."]`. Take that line out before showing the reply, and save it, by adding this right after `reply = ask_model(...)`:

```python
            reply, update = memory_core.AffectiveState.parse_update(reply)
            if update:
                mood.save(update)
```

The state is saved in `databases-and-json/assistant_affective.json`. Change `"assistant"` to any name you like, for example if you run more than one assistant.

## Optional: the Luxdona memory engine

Luxdona is a second, more advanced memory store. It keeps learning which memories turn out to be useful (with a small spiking neural network), tidies and links memories in the background, and can read through a folder of your own documents. Try it once the basic memory is working.

It uses the same embedding model from your `weights` folder:

```python
from luxdona import Luxdona

lux = Luxdona()   # memory only: sends nothing to any AI service
lux.start()       # starts the background work

lux.remember("We shipped version 2 today", "Congratulations on the release!")

shown = set()
for hit in lux.recall("how did the release go?", top_k=5):
    original = str(hit.get("parent_id") or hit["memory_id"])
    if original in shown:
        continue   # another angle on a memory already shown
    shown.add(original)
    print(round(hit["score"], 2), hit["query"], "->", hit["response"])

lux.stop()        # always call this before your program exits
```

Each result has the user's text in `query`, the reply in `response`, a `score` (higher is more relevant) and emotion details such as `emotion_primary`. Luxdona also stores extra "angles" on each memory (its emotion, its key details), so the same memory can come back more than once. Those extra results carry a `parent_id` pointing to the original, which is what the `shown` check above uses to list each memory once.

Good to know:

- Luxdona saves its data in `databases-and-json/luxdona`.
- To let it read your documents, put them in a folder called `reference-library` next to `memory`, or point `LUXDONA_ENTROPY_ROOT` at another folder.
- It also has a simple chat mode for trying it out: `python memory/luxdona.py --adapter anthropic` (other choices include `openai`, `gemini`, `ollama`, `llamacpp` and `memory`). Each adapter reads that provider's usual API key setting. Only use an adapter for a service you're happy to send your messages to.

## Troubleshooting

**`GGUF embed model not found — full embed or nothing`**
The memory can't find your model. Check that the file is in `weights` (not in `memory`), and that its name exactly matches one of the three in Step 4. If it doesn't, set `LOCAL_EMBED_MODEL` to the file's full path.

**`llama-cpp-python not installed — full embed or nothing`**
Run `pip install llama-cpp-python` again, with your virtual environment switched on (you should see `(.venv)`).

**pip fails with an error mentioning a compiler, CMake or "Failed building wheel"**
`llama-cpp-python` and `hnswlib` sometimes have to be built on your computer, which needs build tools.
- Windows: install "Build Tools for Visual Studio" from Microsoft and tick **Desktop development with C++**, then try again.
- Mac: run `xcode-select --install`, then try again.
- Linux: install your system's build tools (on Ubuntu, `sudo apt install build-essential cmake`).
If only `hnswlib` fails, you can skip it.

**`ModuleNotFoundError: No module named 'memory_core'`**
Python can't find the code. Make sure the folder is called `memory`, sits next to `my_agent.py`, and that you kept the `sys.path.insert` line at the top.

**`hnswlib not available, vector search will be slower`**
Just a notice. Everything works. Install `hnswlib` later if search gets slow.

**The memories look wrong or I want to start over**
Close your agent and delete the `databases-and-json` folder. A fresh, empty one is made next time.

**Something else**
Run your agent again and read the last lines of the error. They usually name the file or package that's missing.
