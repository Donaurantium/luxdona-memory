"""Luxdona memory, retrieval, and reflection runtime.

The host initializes Luxdona alongside Memory Core and supplies the shared
embedding provider and document index. This module implements persistent
memory storage, semantic retrieval, state-space cells, background dream cycles,
and reflection. The spiking learner is wired through luxdona_bridge.py.
Its relevance updates use heuristic learning signals, not verified labels.

This source is a review copy; paths resolve relative to the installed project.
"""

__version__ = "1.0.0"

# ─────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────
import os, time, sqlite3, asyncio, threading, random, platform, re, math, json, hashlib, urllib.request, urllib.error, urllib.parse, socket
from collections import deque
from pathlib import Path
from dataclasses import dataclass, field, asdict
from decimal import Decimal, InvalidOperation
from typing import Optional, Any

import numpy as np
import logging
# Background chatter goes to the host's log file, not the chat screen.
logger = logging.getLogger('luxdona')
# Mamba cells drift every loop step; persisting each step wrote ~6 GB/day.
# Save at most this often (seconds) plus always at shutdown. Memories
# themselves (SQLite store) are still written immediately.
CELL_SAVE_SECONDS = float(os.environ.get('LUXDONA_CELL_SAVE_SECONDS', '300'))
try:
    import hnswlib
except Exception:
    hnswlib = None

try:
    import orjson
except Exception:
    class _OrjsonCompat:
        @staticmethod
        def dumps(obj: Any) -> bytes:
            return json.dumps(obj, ensure_ascii=False).encode('utf-8')

        @staticmethod
        def loads(data: Any) -> Any:
            if isinstance(data, bytes):
                data = data.decode('utf-8')
            return json.loads(data)

    orjson = _OrjsonCompat()

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

try:
    from llama_cpp import Llama as _LlamaCpp
except Exception:
    _LlamaCpp = None

# ─────────────────────────────────────────────
# SECTION 0 — CONFIG
# Central knobs. Change here, affects everything.
# ─────────────────────────────────────────────

IS_TERMUX     = 'com.termux' in os.environ.get('PREFIX', '')
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
DATA_DIR      = os.path.join(os.path.dirname(BASE_DIR), 'databases-and-json', 'luxdona')
# Reference-library root for document sampling; override with
# LUXDONA_ENTROPY_ROOT when a different source is required.
ENTROPY_ROOT  = os.environ.get('LUXDONA_ENTROPY_ROOT',
                               os.path.join(os.path.dirname(BASE_DIR), 'reference-library'))
DB_PATH       = os.path.join(DATA_DIR, 'memory.db')
HNSW_PATH     = os.path.join(DATA_DIR, 'hnsw.bin')

EMBEDDER_MODELS    = ['all-mpnet-base-v2']

# ── Embedder model name tag ──────────────────────────────────────────────────
# Set this to the filename stem (or any unique substring) of the GGUF
# embedding model you want luxdona to use. luxdona will search every known
# model directory on the device and return the first .gguf whose filename
# contains this string — you never need to know or hard-code the full path.
#
# Leave as "" to use automatic scoring-based discovery instead.
# Override at runtime without editing this file: export LUXDONA_EMBED_MODEL_NAME="..."
#
# Examples (see installation.md for full minimum-specs guide):
#   LUXDONA_EMBED_MODEL_NAME = "nomic-embed-text-v1.5.Q4_K_M"
#   LUXDONA_EMBED_MODEL_NAME = "mxbai-embed-large-v1.Q4_K_M"
#   LUXDONA_EMBED_MODEL_NAME = "bge-small-en-v1.5.Q8_0"
#   LUXDONA_EMBED_MODEL_NAME = "snowflake-arctic-embed-s-q8_0"        # Termux-tested
#   LUXDONA_EMBED_MODEL_NAME = "embeddinggemma-300m-qat-q4_0"          # Termux-tested
LUXDONA_EMBED_MODEL_NAME: str = os.environ.get('LUXDONA_EMBED_MODEL_NAME', 'bge-large-en-v1.5')


def _find_embed_gguf() -> Optional[str]:
    r"""
    Auto-discover a local GGUF embedding model without hard-wiring any path.

    Resolution order:
      0. Env var  LUXDONA_EMBED_MODEL  (explicit override — always wins if the
         path exists)
      1. data/    directory next to luxdona.py
      2. BASE_DIR directory containing luxdona.py
      3. Current working directory
      4. Common user model roots:
           ~/models  ~/Models  ~/.models  ~/AI/models  ~/ai/models
           ~/gguf    ~/.gguf   ~/llama    ~/llm        ~/LocalAI
           ~/lm-studio/models  (LM Studio default)
           ~/.lmstudio/models
           ~/Library/Application Support/LM Studio/models  (macOS)
           ~/AppData/Local/LM Studio/models                (Windows)
      4b. Windows drive roots C–H (covers flash drives, external HDDs, SD cards):
           D:\  D:\models  D:\gguf  D:\AI\models  D:\llm  (and E–H same pattern)
      5. Termux / Android paths (detected via IS_TERMUX or plain path probing):
           $PREFIX/../home/models   (Termux home/models)
           /sdcard/models           /sdcard/AI/models
           /sdcard/llm              /sdcard/gguf
           $EXTERNAL_STORAGE/models (if env set)
           /storage/emulated/0/models
      6. HuggingFace hub cache — $HF_HUB_CACHE / $HUGGINGFACE_HUB_CACHE
         or ~/.cache/huggingface/hub
      7. GPT4All user-data dirs:
           ~/.local/share/nomic.ai/GPT4All  (Linux/Termux)
           ~/Library/Application Support/nomic.ai/GPT4All  (macOS)
      8. System-wide GGUF stores:
           /usr/local/share/gguf  /usr/share/gguf
           /opt/models            /opt/gguf

    Within each root all .gguf files are collected, then the best one is
    chosen by score (higher = more likely to be an embedding model):

      +12  filename contains 'nomic'  and 'embed'
      +11  filename contains 'mxbai'
      +11  filename contains 'bge'    and ('embed' or 'large' or 'base' or 'small')
      +10  filename contains 'embed'                   (generic embed match)
      + 9  filename contains 'gte'
      + 9  filename contains 'e5'     and ('large' or 'base' or 'small' or 'mistral')
      + 8  filename contains 'minilm' or 'mini-lm'
      + 7  filename contains 'instructor'
      + 7  filename contains 'jina'   and 'embed'
      + 6  filename contains 'paraphrase'
      + 2  filename contains 'text'   (mild tie-break over pure chat models)

    Score 0 = generic GGUF with no embedding signals.
    The first path that yields at least one candidate is used (roots are
    tried in order; once a root has ≥1 file the search stops).
    If a root has exactly one .gguf regardless of score, that file is
    returned immediately (unambiguous lone model).
    Returns None when nothing is found anywhere.
    """
    HOME = os.path.expanduser('~')

    # ── 0. explicit env-var override ────────────────────────────────────────
    explicit = os.environ.get('LUXDONA_EMBED_MODEL', '').strip()
    if explicit and os.path.isfile(explicit):
        return explicit

    # ── helpers ─────────────────────────────────────────────────────────────
    def _gguf_files_in(root: str) -> list[str]:
        """Return sorted list of all .gguf files under root (silences errors)."""
        hits: list[str] = []
        if not root or not os.path.isdir(root):
            return hits
        try:
            for dirpath, _dirs, filenames in os.walk(root):
                for fn in filenames:
                    if fn.lower().endswith('.gguf'):
                        hits.append(os.path.join(dirpath, fn))
        except (PermissionError, OSError):
            pass
        return sorted(hits)

    # Embedding-quality score: higher = more likely an embedding model.
    _EMBED_KEYWORDS: list[tuple[int, list[str]]] = [
        (12, ['nomic',       'embed']),
        (11, ['mxbai']),
        (11, ['bge',         'embed']),
        (11, ['bge',         'large']),
        (11, ['bge',         'base']),
        (11, ['bge',         'small']),
        (10, ['embed']),
        ( 9, ['gte']),
        ( 9, ['e5',          'large']),
        ( 9, ['e5',          'base']),
        ( 9, ['e5',          'small']),
        ( 9, ['e5',          'mistral']),
        ( 8, ['minilm']),
        ( 8, ['mini-lm']),
        ( 7, ['instructor']),
        ( 7, ['jina',        'embed']),
        ( 6, ['paraphrase']),
        ( 2, ['text']),
    ]

    def _score(path: str) -> int:
        name = os.path.basename(path).lower()
        for score, keywords in _EMBED_KEYWORDS:
            if all(kw in name for kw in keywords):
                return score
        return 0

    def _best_in(root: str) -> Optional[str]:
        """Return the highest-scoring .gguf in root, or None."""
        files = _gguf_files_in(root)
        if not files:
            return None
        if len(files) == 1:
            return files[0]   # lone model — unambiguous
        ranked = sorted(files, key=_score, reverse=True)
        # Only return a scored hit; don't blindly pick a chat model
        if _score(ranked[0]) > 0:
            return ranked[0]
        return None

    # ── search roots ────────────────────────────────────────────────────────
    termux_home = os.path.join(
        os.environ.get('PREFIX', '/data/data/com.termux/files/usr'),
        '..', 'home'
    )
    external = os.environ.get('EXTERNAL_STORAGE', '')

    # Windows drive roots: check C–H drive letters (covers internal drives,
    # external HDDs, USB flash drives, SD cards — user can drop a GGUF anywhere
    # on any attached drive and luxdona will find it).
    _win_drive_roots: list[str] = []
    for _letter in 'CDEFGH':
        _drive = f'{_letter}:\\'
        if os.path.isdir(_drive):
            _win_drive_roots.extend([
                _drive,
                os.path.join(_drive, 'models'),
                os.path.join(_drive, 'gguf'),
                os.path.join(_drive, 'AI', 'models'),
                os.path.join(_drive, 'llm'),
            ])

    search_roots: list[str] = [
        # 1 — data/ and script dir
        DATA_DIR,
        BASE_DIR,
        # USB drive models dir (portable — resolved relative to this file)
        str(Path(os.path.abspath(__file__)).parent.parent.parent / 'models'),
        # 3 — cwd
        os.getcwd(),
        # 4 — common desktop / server model roots
        os.path.join(HOME, 'models'),
        os.path.join(HOME, 'Models'),
        os.path.join(HOME, '.models'),
        os.path.join(HOME, 'AI', 'models'),
        os.path.join(HOME, 'ai', 'models'),
        os.path.join(HOME, 'gguf'),
        os.path.join(HOME, '.gguf'),
        os.path.join(HOME, 'llama'),
        os.path.join(HOME, 'llm'),
        os.path.join(HOME, 'LocalAI'),
        # LM Studio
        os.path.join(HOME, 'lm-studio', 'models'),
        os.path.join(HOME, '.lmstudio', 'models'),
        os.path.join(HOME, 'Library', 'Application Support', 'LM Studio', 'models'),
        os.path.join(HOME, 'AppData', 'Local', 'LM Studio', 'models'),
        # 4b — Windows drive roots (flash drives, secondary drives, etc.)
        *_win_drive_roots,
        # 5 — Termux / Android
        os.path.join(termux_home, 'models'),
        '/sdcard/models',
        '/sdcard/AI/models',
        '/sdcard/llm',
        '/sdcard/gguf',
        '/storage/emulated/0/models',
        os.path.join(external, 'models') if external else '',
        # 6 — HuggingFace hub cache
        (
            os.environ.get('HF_HUB_CACHE')
            or os.environ.get('HUGGINGFACE_HUB_CACHE')
            or os.path.join(HOME, '.cache', 'huggingface', 'hub')
        ),
        # 7 — GPT4All
        os.path.join(HOME, '.local', 'share', 'nomic.ai', 'GPT4All'),
        os.path.join(HOME, 'Library', 'Application Support', 'nomic.ai', 'GPT4All'),
        # 8 — system-wide
        '/usr/local/share/gguf',
        '/usr/share/gguf',
        '/opt/models',
        '/opt/gguf',
    ]

    # ── 1. name-tag search: find by filename across all roots ───────────────
    # When LUXDONA_EMBED_MODEL_NAME is set, search every root for a .gguf
    # whose filename contains that string (case-insensitive).  The first
    # match wins.  If the tag is set but nothing matches, we warn and return
    # None immediately — we do NOT silently fall back to a random model.
    model_name = LUXDONA_EMBED_MODEL_NAME.strip()
    if model_name:
        for root in search_roots:
            if not root:
                continue
            for f in _gguf_files_in(root):
                if model_name.lower() in os.path.basename(f).lower():
                    return f
        # Old text claimed a hash-bucket fallback; none
        # exists. EmbedderSwarm.load() uses Memory Core's shared GGUF embedder
        # and raises if it cannot load: full embed or nothing.
        logger.info(
            f'[luxdona] LUXDONA_EMBED_MODEL_NAME="{model_name}" matched no .gguf in the search '
            f'paths; using Memory Core\'s shared GGUF embedder (no hash fallback exists).'
        )
        return None

    # ── 2. scoring-based auto-discovery (name tag not set) ──────────────────
    for root in search_roots:
        if not root:
            continue
        hit = _best_in(root)
        if hit:
            return hit

    return None


LLAMA_EMBED_MODEL: Optional[str] = None  # Shared loader resolves the project's weights/ directory.
TOP_K              = 10
SIM_THRESHOLD      = 0.35       # below this → tunneling
TUNNEL_ALPHA       = 1.5
FILE_ENTROPY_INTERVAL = 8 * 60 * 60  # eight hours between file entropy cycles
SUCCESS_BOOST      = 0.1
FAILURE_DECAY      = 0.03
DEFAULT_ADAPTER    = 'memory'  # default is local memory-only; host apps may attach a provider adapter explicitly
HILBERT_REMAP_THRESHOLD = 64
INSIGHT_INTERVAL   = float(os.environ.get('LUXDONA_INSIGHT_INTERVAL', '3600'))  # seconds between insight cycles (default 1 hour)

# 27 primary emotions (Cowen & Keltner model)
# Complete emotion taxonomy — derived from _EMOTION_VA at bottom of config.
# Contains all tracked states: 27 C&K primaries + sub-emotions + cross-taxonomy.
# Populated after _EMOTION_VA is defined (see end of config block).
EMOTIONS: list[str] = []   # filled by _build_emotion_list() after _EMOTION_VA



# ─────────────────────────────────────────────
# SECTION 1 — STORAGE (Hilbert Hotel)
# Integer room IDs, HNSW index, SQLite metadata.
# Math ref: §1 Hilbert Hotel, §4 Entanglement, §6 Wormhole
# ─────────────────────────────────────────────

class MemoryStore:
    """
    Assigns Hilbert room IDs, persists vectors in HNSW, metadata in SQLite.
    Tables: memories, entanglement, wormholes
    On ID exhaustion/prune: remap n→2n (Hilbert shift), freeing odd rooms.
    """

    def __init__(self, dim: int):
        self.dim = dim
        self.index: Optional[hnswlib.Index] = None if hnswlib is not None else None
        self.db: Optional[sqlite3.Connection] = None
        self._lock = threading.RLock()
        self._max_elements = 2048
        self._label_to_id: dict[int, str] = {}
        self._id_to_label: dict[str, int] = {}

    def init(self):
        os.makedirs(DATA_DIR, exist_ok=True)
        self.db = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=10.0)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")   # concurrent reads while writing
        with self.db:
            self.db.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    label_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    memory_id TEXT NOT NULL UNIQUE,
                    parent_id TEXT,
                    vector_blob BLOB NOT NULL,
                    metadata_json BLOB NOT NULL,
                    is_subvector INTEGER NOT NULL DEFAULT 0,
                    is_deleted INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            self.db.execute("CREATE INDEX IF NOT EXISTS idx_memories_parent ON memories(parent_id)")
            self.db.execute("CREATE INDEX IF NOT EXISTS idx_memories_deleted ON memories(is_deleted)")
            self.db.execute(
                """
                CREATE TABLE IF NOT EXISTS entanglement (
                    from_id TEXT NOT NULL,
                    to_id TEXT NOT NULL,
                    score REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (from_id, to_id)
                )
                """
            )
            self.db.execute(
                """
                CREATE TABLE IF NOT EXISTS wormholes (
                    from_id TEXT NOT NULL,
                    to_id TEXT NOT NULL,
                    strength REAL NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (from_id, to_id)
                )
                """
            )
            self.db.execute(
                """
                CREATE TABLE IF NOT EXISTS task_log (
                    task_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    description TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    success_bool INTEGER NOT NULL,
                    score REAL NOT NULL,
                    timestamp REAL NOT NULL,
                    memory_ids_json BLOB NOT NULL
                )
                """
            )
        self._rebuild_index()

    def _serialize_vector(self, vector: np.ndarray) -> bytes:
        arr = np.asarray(vector, dtype=np.float32)
        if arr.shape[0] != self.dim:
            if arr.shape[0] < self.dim:
                arr = np.pad(arr, (0, self.dim - arr.shape[0]))
            else:
                arr = arr[:self.dim]
        return arr.astype(np.float32).tobytes()

    def _deserialize_vector(self, blob: bytes) -> np.ndarray:
        arr = np.frombuffer(blob, dtype=np.float32)
        if arr.shape[0] != self.dim:
            if arr.shape[0] < self.dim:
                arr = np.pad(arr, (0, self.dim - arr.shape[0]))
            else:
                arr = arr[:self.dim]
        return arr.astype(np.float32)

    def _normalize_id(self, memory_id: Any) -> str:
        # Preserve arbitrary decimal-path precision and significant trailing
        # zeroes. Legacy numeric inputs can only retain their existing precision.
        try:
            text = format(memory_id, 'f') if isinstance(memory_id, Decimal) else str(memory_id)
            if 'e' in text.lower():
                text = format(Decimal(text), 'f')
            if not re.fullmatch(r'[0-9]+(?:\.[0-9]+)?', text):
                return text
            integer, dot, fraction = text.partition('.')
            return str(int(integer)) + (dot + fraction if dot else '')
        except (InvalidOperation, ValueError):
            return str(memory_id)

    def _coerce_public_id(self, memory_id: str) -> str:
        return self._normalize_id(memory_id)

    def _decimal_depth(self, memory_id: Any) -> int:
        text = self._normalize_id(memory_id)
        return len(text.split('.', 1)[1]) if '.' in text else 0

    def _hilbert_shift_id(self, memory_id: Any) -> str:
        text = self._normalize_id(memory_id)
        if '.' not in text:
            return str(int(text) * 2)
        integer, fractional = text.split('.', 1)
        return f"{int(integer) * 2}.{fractional}"

    def _ensure_index_capacity(self, needed: int) -> None:
        if hnswlib is None or self.index is None:
            return
        if needed <= self._max_elements:
            return
        new_cap = self._max_elements
        while new_cap < needed:
            new_cap *= 2
        self.index.resize_index(new_cap)
        self._max_elements = new_cap

    def _rebuild_index(self) -> None:
        self._label_to_id = {}
        self._id_to_label = {}
        if self.db is None:
            return
        rows = self.db.execute(
            "SELECT label_id, memory_id, vector_blob FROM memories WHERE is_deleted = 0 ORDER BY label_id"
        ).fetchall()

        if hnswlib is not None:
            self._max_elements = max(2048, len(rows) * 2 + 16)
            self.index = hnswlib.Index(space='cosine', dim=self.dim)
            self.index.init_index(max_elements=self._max_elements, ef_construction=200, M=16)
            self.index.set_ef(max(50, TOP_K * 4))
        else:
            self.index = None

        if not rows:
            return

        if self.index is not None:
            vectors = []
            labels = []
            for row in rows:
                label_id = int(row['label_id'])
                memory_id = str(row['memory_id'])
                vectors.append(self._deserialize_vector(row['vector_blob']))
                labels.append(label_id)
                self._label_to_id[label_id] = memory_id
                self._id_to_label[memory_id] = label_id
            self.index.add_items(np.vstack(vectors), np.array(labels, dtype=np.int32))
        else:
            for row in rows:
                label_id = int(row['label_id'])
                memory_id = str(row['memory_id'])
                self._label_to_id[label_id] = memory_id
                self._id_to_label[memory_id] = label_id

    def next_room(self) -> int:
        if self.db is None:
            raise RuntimeError('[MemoryStore] init() must be called before next_room().')
        with self._lock:
            rows = self.db.execute(
                """
                SELECT memory_id FROM memories
                WHERE is_deleted = 0 AND parent_id IS NULL
                ORDER BY CAST(memory_id AS REAL) ASC
                """
            ).fetchall()
        candidate = 1
        for row in rows:
            room = int(row['memory_id'])
            if room < candidate:
                continue
            if room == candidate:
                candidate += 1
                continue
            if room > candidate:
                break
        return candidate

    def _active_parent_count(self) -> int:
        if self.db is None:
            raise RuntimeError('[MemoryStore] init() must be called before _active_parent_count().')
        with self._lock:
            row = self.db.execute(
                "SELECT COUNT(*) AS c FROM memories WHERE is_deleted = 0 AND parent_id IS NULL"
            ).fetchone()
        return int(row['c']) if row else 0

    def _maybe_auto_remap(self, requested_room: int) -> int:
        """
        Trigger Hilbert remapping when the parent room frontier grows densely enough
        that we should reclaim the freed odd slots. After remap, room assignment
        switches to the lowest available positive integer, so the odd rooms actually
        get reused.
        """
        threshold = int(os.environ.get('LUXDONA_HILBERT_REMAP_THRESHOLD', str(HILBERT_REMAP_THRESHOLD)))
        if requested_room < threshold:
            return requested_room
        parent_count = self._active_parent_count()
        if requested_room <= parent_count:
            return requested_room
        self.remap_ids()
        return self.next_room()

    def _insert_or_update(self, memory_id: str, vector: np.ndarray, metadata: dict) -> int:
        if self.db is None:
            raise RuntimeError('[MemoryStore] init() must be called before store().')
        now = time.time()
        parent_id = metadata.get('parent_id')
        parent_id = self._normalize_id(parent_id) if parent_id is not None else None
        payload = dict(metadata)
        payload['id'] = self._coerce_public_id(memory_id)
        payload['parent_id'] = self._coerce_public_id(parent_id) if parent_id is not None else None
        payload.setdefault('persisted_at', now)
        payload.setdefault('updated_at', now)
        vector_blob = self._serialize_vector(vector)
        meta_blob = orjson.dumps(payload)
        is_subvector = 1 if parent_id is not None else 0

        with self.db:
            existing = self.db.execute(
                "SELECT label_id FROM memories WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()
            if existing:
                label_id = int(existing['label_id'])
                self.db.execute(
                    """
                    UPDATE memories
                    SET parent_id = ?, vector_blob = ?, metadata_json = ?, is_subvector = ?,
                        is_deleted = 0, updated_at = ?
                    WHERE label_id = ?
                    """,
                    (parent_id, vector_blob, meta_blob, is_subvector, now, label_id),
                )
            else:
                cur = self.db.execute(
                    """
                    INSERT INTO memories(memory_id, parent_id, vector_blob, metadata_json, is_subvector, is_deleted, created_at, updated_at)
                    VALUES(?, ?, ?, ?, ?, 0, ?, ?)
                    """,
                    (memory_id, parent_id, vector_blob, meta_blob, is_subvector, now, now),
                )
                label_id = int(cur.lastrowid)

        self._label_to_id[label_id] = memory_id
        self._id_to_label[memory_id] = label_id
        if existing:
            # Update path: vector may have changed, full rebuild needed
            self._rebuild_index()
        elif self.index is not None:
            # Insert path: add incrementally — avoids O(n) rebuild on every write
            self._ensure_index_capacity(label_id + 1)
            vec = np.asarray(vector, dtype=np.float32)
            if vec.shape[0] < self.dim:
                vec = np.pad(vec, (0, self.dim - vec.shape[0]))
            elif vec.shape[0] > self.dim:
                vec = vec[:self.dim]
            self.index.add_items(np.array([vec], dtype=np.float32), np.array([label_id], dtype=np.int32))
        return label_id

    def store(self, vector: np.ndarray, metadata: dict) -> float:
        with self._lock:
            assigned = metadata.get('id', metadata.get('memory_id'))
            normalized_assigned = self._normalize_id(assigned) if assigned is not None else None
            if normalized_assigned in (None, '', '0', '0.0'):
                next_candidate = self.next_room()
                assigned = self._maybe_auto_remap(next_candidate)
            memory_id = self._normalize_id(assigned)
            self._insert_or_update(memory_id, vector, metadata)
            return self._normalize_id(memory_id)

    def search(self, query: np.ndarray, top_k: int = TOP_K) -> list[tuple]:
        if self.db is None:
            raise RuntimeError('[MemoryStore] init() must be called before search().')
        query_vec = np.asarray(query, dtype=np.float32)
        if query_vec.shape[0] != self.dim:
            if query_vec.shape[0] < self.dim:
                query_vec = np.pad(query_vec, (0, self.dim - query_vec.shape[0]))
            else:
                query_vec = query_vec[:self.dim]

        results: list[tuple] = []
        with self._lock:
            if self.index is not None and self._label_to_id:
                k = min(top_k, len(self._label_to_id))
                labels, distances = self.index.knn_query(np.array([query_vec], dtype=np.float32), k=k)
                for label, distance in zip(labels[0], distances[0]):
                    memory_id = self._label_to_id.get(int(label))
                    if memory_id is None:
                        continue
                    row = self.db.execute(
                        "SELECT metadata_json FROM memories WHERE memory_id = ? AND is_deleted = 0",
                        (memory_id,),
                    ).fetchone()
                    metadata = orjson.loads(row['metadata_json']) if row is not None else {}
                    score = 1.0 - float(distance)
                    results.append((self._coerce_public_id(memory_id), score, metadata))
                return results

            rows = self.db.execute(
                "SELECT memory_id, metadata_json, vector_blob FROM memories WHERE is_deleted = 0"
            ).fetchall()
        for row in rows:
            vector = self._deserialize_vector(row['vector_blob'])
            denom = float(np.linalg.norm(query_vec) * np.linalg.norm(vector))
            score = 0.0 if denom < 1e-10 else float(np.dot(query_vec, vector) / denom)
            metadata = orjson.loads(row['metadata_json'])
            results.append((self._coerce_public_id(str(row['memory_id'])), score, metadata))
        results.sort(key=lambda item: item[1], reverse=True)
        return results[:top_k]

    def get(self, memory_id: float) -> dict:
        if self.db is None:
            raise RuntimeError('[MemoryStore] init() must be called before get().')
        normalized = self._normalize_id(memory_id)
        with self._lock:
            row = self.db.execute(
                "SELECT memory_id, parent_id, metadata_json, is_subvector, created_at, updated_at FROM memories WHERE memory_id = ? AND is_deleted = 0",
                (normalized,),
            ).fetchone()
        if row is None:
            return {}
        metadata = orjson.loads(row['metadata_json'])
        metadata.setdefault('id', self._coerce_public_id(str(row['memory_id'])))
        metadata.setdefault('parent_id', self._coerce_public_id(str(row['parent_id'])) if row['parent_id'] is not None else None)
        metadata.setdefault('is_subvector', bool(row['is_subvector']))
        metadata.setdefault('created_at', row['created_at'])
        metadata.setdefault('updated_at', row['updated_at'])
        return metadata

    def load_vector(self, memory_id: float) -> Optional[np.ndarray]:
        if self.db is None:
            raise RuntimeError('[MemoryStore] init() must be called before load_vector().')
        with self._lock:
            row = self.db.execute(
                "SELECT vector_blob FROM memories WHERE memory_id = ? AND is_deleted = 0",
                (self._normalize_id(memory_id),),
            ).fetchone()
        if row is None:
            return None
        return self._deserialize_vector(row['vector_blob'])

    def remap_ids(self):
        if self.db is None:
            raise RuntimeError('[MemoryStore] init() must be called before remap_ids().')
        with self._lock, self.db:
            rows = self.db.execute(
                "SELECT label_id, memory_id, parent_id, metadata_json FROM memories WHERE is_deleted = 0 ORDER BY LENGTH(memory_id), memory_id"
            ).fetchall()
            mapping: dict[str, str] = {}
            temp_mapping: dict[str, str] = {}
            for row in rows:
                old_id = str(row['memory_id'])
                mapping[old_id] = self._hilbert_shift_id(old_id)
                temp_mapping[old_id] = f"__hilbert_tmp__{int(row['label_id'])}"

            for row in rows:
                old_id = str(row['memory_id'])
                temp_id = temp_mapping[old_id]
                old_parent = row['parent_id']
                temp_parent = temp_mapping.get(str(old_parent)) if old_parent is not None else None
                meta = orjson.loads(row['metadata_json'])
                meta['id'] = temp_id
                meta['parent_id'] = temp_parent
                self.db.execute(
                    """
                    UPDATE memories
                    SET memory_id = ?, parent_id = ?, metadata_json = ?, updated_at = ?
                    WHERE label_id = ?
                    """,
                    (temp_id, temp_parent, orjson.dumps(meta), time.time(), int(row['label_id'])),
                )

            for row in rows:
                old_id = str(row['memory_id'])
                new_id = mapping[old_id]
                old_parent = row['parent_id']
                new_parent = mapping.get(str(old_parent)) if old_parent is not None else None
                meta = orjson.loads(row['metadata_json'])
                meta['id'] = self._coerce_public_id(new_id)
                meta['parent_id'] = self._coerce_public_id(new_parent) if new_parent is not None else None
                self.db.execute(
                    """
                    UPDATE memories
                    SET memory_id = ?, parent_id = ?, metadata_json = ?, updated_at = ?
                    WHERE label_id = ?
                    """,
                    (new_id, new_parent, orjson.dumps(meta), time.time(), int(row['label_id'])),
                )

            ent_rows = self.db.execute("SELECT from_id, to_id, score, updated_at FROM entanglement").fetchall()
            self.db.execute("DELETE FROM entanglement")
            for row in ent_rows:
                self.db.execute(
                    "INSERT INTO entanglement(from_id, to_id, score, updated_at) VALUES(?, ?, ?, ?)",
                    (
                        mapping.get(str(row['from_id']), str(row['from_id'])),
                        mapping.get(str(row['to_id']), str(row['to_id'])),
                        row['score'],
                        row['updated_at'],
                    ),
                )

            worm_rows = self.db.execute("SELECT from_id, to_id, strength, created_at FROM wormholes").fetchall()
            self.db.execute("DELETE FROM wormholes")
            for row in worm_rows:
                self.db.execute(
                    "INSERT INTO wormholes(from_id, to_id, strength, created_at) VALUES(?, ?, ?, ?)",
                    (
                        mapping.get(str(row['from_id']), str(row['from_id'])),
                        mapping.get(str(row['to_id']), str(row['to_id'])),
                        row['strength'],
                        row['created_at'],
                    ),
                )
        self._rebuild_index()

    def add_entanglement(self, id_a: float, id_b: float, score: float):
        if self.db is None:
            raise RuntimeError('[MemoryStore] init() must be called before add_entanglement().')
        a = self._normalize_id(id_a)
        b = self._normalize_id(id_b)
        now = time.time()
        with self._lock:
            for left, right in ((a, b), (b, a)):
                self.db.execute(
                    """
                    INSERT INTO entanglement(from_id, to_id, score, updated_at)
                    VALUES(?, ?, ?, ?)
                    ON CONFLICT(from_id, to_id) DO UPDATE SET
                        score = excluded.score,
                        updated_at = excluded.updated_at
                    """,
                    (left, right, float(score), now),
                )
            self.db.commit()

    def get_entangled(self, memory_id: float) -> list[tuple]:
        if self.db is None:
            raise RuntimeError('[MemoryStore] init() must be called before get_entangled().')
        with self._lock:
            rows = self.db.execute(
                "SELECT to_id, score FROM entanglement WHERE from_id = ? ORDER BY score DESC",
                (self._normalize_id(memory_id),),
            ).fetchall()
        return [(self._coerce_public_id(str(row['to_id'])), float(row['score'])) for row in rows]

    def add_wormhole(self, from_id: float, to_id: float, strength: float):
        if self.db is None:
            raise RuntimeError('[MemoryStore] init() must be called before add_wormhole().')
        now = time.time()
        with self._lock:
            self.db.execute(
                """
                INSERT INTO wormholes(from_id, to_id, strength, created_at)
                VALUES(?, ?, ?, ?)
                ON CONFLICT(from_id, to_id) DO UPDATE SET
                    strength = excluded.strength,
                    created_at = excluded.created_at
                """,
                (self._normalize_id(from_id), self._normalize_id(to_id), float(strength), now),
            )
            self.db.commit()

    def get_wormholes(self, memory_id: float) -> list[tuple]:
        if self.db is None:
            raise RuntimeError('[MemoryStore] init() must be called before get_wormholes().')
        with self._lock:
            rows = self.db.execute(
                "SELECT to_id, strength FROM wormholes WHERE from_id = ? ORDER BY strength DESC",
                (self._normalize_id(memory_id),),
            ).fetchall()
        return [(self._coerce_public_id(str(row['to_id'])), float(row['strength'])) for row in rows]

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None


# ─────────────────────────────────────────────
# SECTION 2 — SUB-VECTORS (Cantor Diagonal)
# Infinite decimal hierarchy per memory.
# Math ref: §2 Cantor Diagonal
# ─────────────────────────────────────────────

class SubVectorManager:
    """
    Every integer memory 42 can have 42.1, 42.2, 42.11, 42.12 ...
    Each sub-vector = a different emotional/temporal/semantic facet.
    Score = time_weight × emotion_weight × relevance_score.
    """

    def __init__(self, store: MemoryStore):
        self.store = store
        self.tagger = EmotionalTagger()

    def _next_child_id(self, parent_id: str) -> str:
        # Elias-gamma-style prefix-free decimal path segments use only 1/2,
        # so siblings cannot collide with descendants or lose trailing zeroes.
        parent_text = self.store._normalize_id(parent_id)
        used = {self.store._normalize_id(child['id']) for child in self.get_children(parent_text)}
        n = 1
        while True:
            bits = format(n, 'b')
            segment = '1' * (len(bits) - 1) + bits.translate(str.maketrans('01', '12'))
            candidate = parent_text + ('.' if '.' not in parent_text else '') + segment
            # Older stores used a different path scheme. A candidate that is
            # not a direct child may already belong to another legacy record.
            exists = self.store.db.execute('SELECT 1 FROM memories WHERE memory_id = ?', (candidate,)).fetchone()
            if candidate not in used and not exists:
                return candidate
            n += 1

    def create(self, parent_id: float, vector: np.ndarray, metadata: dict) -> float:
        with self.store._lock:
            child_id = self._next_child_id(parent_id)
            payload = dict(metadata)
            payload['id'] = child_id
            payload['parent_id'] = self.store._normalize_id(parent_id)
            payload['cantor_depth'] = self.store._decimal_depth(child_id)
            payload['cantor_path'] = child_id.split('.', 1)[1]
            payload['subvector_role'] = payload.get('subvector_role', 'facet')
            return self.store.store(vector, payload)

    def get_children(self, parent_id: float) -> list[dict]:
        if self.store.db is None:
            raise RuntimeError('[SubVectorManager] store.init() must be called before get_children().')
        parent_text = self.store._normalize_id(parent_id)
        rows = self.store.db.execute(
            """
            SELECT memory_id, metadata_json FROM memories
            WHERE parent_id = ? AND is_deleted = 0
            ORDER BY CAST(memory_id AS REAL)
            """,
            (parent_text,),
        ).fetchall()
        children = []
        for row in rows:
            meta = orjson.loads(row['metadata_json'])
            meta.setdefault('id', self.store._coerce_public_id(str(row['memory_id'])))
            children.append(meta)
        return children

    def score(self, sub_id: float, now: float) -> float:
        metadata = self.store.get(sub_id)
        if not metadata:
            return 0.0

        timestamp = float(metadata.get('timestamp', now))
        fallback = MemoryMetadata(
            id=str(metadata.get('id', '0')),
            parent_id=metadata.get('parent_id'),
            timestamp=timestamp,
            day_of_week=int(metadata.get('day_of_week', 0)),
            time_of_day=float(metadata.get('time_of_day', 0.0)),
            emotion_primary=str(metadata.get('emotion_primary', 'interest')),
            emotion_secondary=str(metadata.get('emotion_secondary', metadata.get('emotion_primary', 'interest'))),
            emotion_family=str(metadata.get('emotion_family', 'general')),
            emotion_blend=list(metadata.get('emotion_blend', [])),
            emotion_tags=list(metadata.get('emotion_tags', [])),
            emotion_confidence=float(metadata.get('emotion_confidence', 0.5)),
            emotion_valence=float(metadata.get('emotion_valence', 0.0)),
            emotion_arousal=float(metadata.get('emotion_arousal', 0.0)),
            emotion_dominance=float(metadata.get('emotion_dominance', 0.0)),
            emotion_novelty=float(metadata.get('emotion_novelty', 0.0)),
            ai_native_signal=float(metadata.get('ai_native_signal', 0.0)),
            affect_signature=dict(metadata.get('affect_signature', {})),
            relevance_score=float(metadata.get('relevance_score', 1.0)),
            access_count=int(metadata.get('access_count', 0)),
            last_accessed=float(metadata.get('last_accessed', timestamp)),
        )
        time_weight = self.tagger.time_weight(fallback, now)
        emotional_salience = float(np.clip(
            0.35
            + 0.35 * fallback.emotion_confidence
            + 0.20 * fallback.emotion_arousal
            + 0.10 * fallback.ai_native_signal,
            0.0,
            1.0,
        ))
        return float(np.clip(time_weight * emotional_salience * fallback.relevance_score, 0.0, 1.0))


# ─────────────────────────────────────────────
# SECTION 3 — EMBEDDER SWARM (Superposition)
# Multiple tiny models → weighted sum = superposition vector.
# Math ref: §3 Quantum Superposition
# ─────────────────────────────────────────────

class EmbedderSwarm:
    """
    Loads EMBEDDER_MODELS locally. Each sees text differently.
    Output: L2-normalized weighted sum across all model embeddings.
    Same memory surfaces differently depending on query — that's the superposition.
    """

    def __init__(self, embedder=None):
        self._shared_embedder = embedder
        self._models:  list[SentenceTransformer] = []
        self._weights: list[float] = []
        self._dim:     int = 0
        self._llama:   Optional[Any] = None   # llama-cpp-python Llama instance
        self._llama_lock: threading.Lock = threading.Lock()  # llama-cpp is not thread-safe

    @property
    def dim(self) -> int:
        return self._dim

    def load(self):
        """Load local GGUF embedding model. Full embed or nothing."""
        if self._shared_embedder is None:
            from luxdona_nuance import get_shared_embedder
            self._shared_embedder = get_shared_embedder()
        self._dim = self._shared_embedder.dim

    def _load_local_fallback(self) -> None:
        """Load GGUF embedding model via llama-cpp. Full embed or nothing."""
        os.makedirs(DATA_DIR, exist_ok=True)
        if _LlamaCpp is not None and LLAMA_EMBED_MODEL and os.path.isfile(LLAMA_EMBED_MODEL):
            try:
                self._llama = _LlamaCpp(
                    model_path=LLAMA_EMBED_MODEL,
                    embedding=True,
                    n_ctx=4096,
                    n_batch=512,
                    verbose=False,
                )
                probe = self._llama.embed('probe')
                self._dim = len(probe[0]) if isinstance(probe[0], list) else len(probe)
                print(f'[EmbedderSwarm] llama-cpp embedding loaded from {LLAMA_EMBED_MODEL} (dim={self._dim})')
                return
            except Exception as e:
                self._llama = None
                print(f'[EmbedderSwarm] llama-cpp embedding failed: {e}')
        raise RuntimeError(f'[EmbedderSwarm] GGUF embed model not found at {LLAMA_EMBED_MODEL} — full embed or nothing')

    def embed(self, text: str) -> np.ndarray:
        """Embed via local GGUF. Full embed or nothing."""
        if self._dim <= 0:
            raise RuntimeError('[EmbedderSwarm] Call load() first.')
        if self._shared_embedder is not None:
            vec = np.asarray(self._shared_embedder.embed(text or ' '), dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            return vec / norm if norm > 1e-10 else vec
        if self._llama is not None:
            return self._llama_embed(text)
        raise RuntimeError('[EmbedderSwarm] no GGUF embed model loaded — full embed or nothing')

    def _llama_embed(self, text: str) -> np.ndarray:
        """Embed via llama-cpp-python (local GGUF model, no cloud)."""
        with self._llama_lock:
            raw = self._llama.embed(text or ' ')
        vec = np.array(raw[0] if isinstance(raw[0], list) else raw, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-10:
            vec /= norm
        return vec


    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        """Batch embed for the below loop where throughput > diversity."""
        return [self.embed(t) for t in texts]


# ─────────────────────────────────────────────
# SECTION 4 — EMOTIONAL + TEMPORAL TAGGER
# Tags every vector with affective + time metadata.
# Math ref: §9 Emotional + Temporal Tagging
# ─────────────────────────────────────────────

@dataclass
class MemoryMetadata:
    """
    The metadata envelope attached to every vector (and sub-vector).
    Expanded beyond the 27 Cowen & Keltner primaries to include sub-emotions,
    blended states, and AI-native affective textures that are hard to name.
    """
    id:                str = '0'
    parent_id:         Optional[str] = None
    timestamp:         float = field(default_factory=time.time)
    day_of_week:       int   = 0        # 0=Mon … 6=Sun
    time_of_day:       float = 0.0      # normalized 0.0–1.0
    emotion_primary:   str   = 'calmness'
    emotion_secondary: str   = 'interest'
    emotion_family:    str   = 'equilibrium'
    emotion_blend:     list[str] = field(default_factory=list)
    emotion_tags:      list[str] = field(default_factory=list)
    emotion_confidence: float = 0.0
    emotion_valence:   float = 0.0      # -1 → +1
    emotion_arousal:   float = 0.0      # 0 → 1
    emotion_dominance: float = 0.0      # -1 → +1
    emotion_novelty:   float = 0.0      # 0 → 1
    ai_native_signal:  float = 0.0      # 0 → 1
    affect_signature:  dict[str, float] = field(default_factory=dict)
    relevance_score:   float = 1.0      # boosted/decayed by RSI
    access_count:      int   = 0
    last_accessed:     float = field(default_factory=time.time)


def _normalize_emotion_name(name: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', (name or '').strip().lower()).strip('_')


# Core valence/arousal anchor points for the 27 primary Cowen & Keltner emotions.
_EMOTION_VA: dict[str, tuple[float, float]] = {
    'admiration':             ( 0.70,  0.40),
    'adoration':              ( 0.80,  0.50),
    'aesthetic_appreciation': ( 0.60,  0.30),
    'amusement':              ( 0.70,  0.60),
    'anger':                  (-0.70,  0.80),
    'anxiety':                (-0.60,  0.70),
    'awe':                    ( 0.50,  0.60),
    'awkwardness':            (-0.30,  0.40),
    'boredom':                (-0.30,  0.20),
    'calmness':               ( 0.30,  0.10),
    'confusion':              (-0.20,  0.40),
    'craving':                ( 0.20,  0.60),
    'disgust':                (-0.80,  0.50),
    'empathic_pain':          (-0.50,  0.40),
    'entrancement':           ( 0.40,  0.50),
    'excitement':             ( 0.80,  0.90),
    'fear':                   (-0.80,  0.90),
    'horror':                 (-0.90,  0.90),
    'interest':               ( 0.40,  0.50),
    'joy':                    ( 0.90,  0.70),
    'nostalgia':              ( 0.20,  0.30),
    'relief':                 ( 0.60,  0.20),
    'romance':                ( 0.70,  0.50),
    'sadness':                (-0.70,  0.30),
    'satisfaction':           ( 0.70,  0.20),
    'sexual_desire':          ( 0.60,  0.80),
    'surprise':               ( 0.10,  0.80),
}

_EMOTION_TAXONOMY_RAW: dict[str, dict[str, Any]] = {
    'admiration': {'family': 'attachment', 'parent': None, 'va': (0.70, 0.40), 'dominance': 0.30,
                   'keywords': ['impressive', 'respect', 'brilliant', 'talented', 'look up to', 'inspiring']},
    'adoration': {'family': 'attachment', 'parent': None, 'va': (0.80, 0.50), 'dominance': 0.20,
                  'keywords': ['adorable', 'precious', 'love so much', 'melt', 'cherish']},
    'aesthetic_appreciation': {'family': 'wonder', 'parent': None, 'va': (0.60, 0.30), 'dominance': 0.10,
                               'keywords': ['beautiful', 'elegant', 'gorgeous', 'art', 'design', 'visually stunning']},
    'amusement': {'family': 'joy', 'parent': None, 'va': (0.70, 0.60), 'dominance': 0.20,
                  'keywords': ['funny', 'lol', 'haha', 'hilarious', 'laugh', 'witty', 'lmao']},
    'anger': {'family': 'threat', 'parent': None, 'va': (-0.70, 0.80), 'dominance': 0.70,
              'keywords': ['angry', 'furious', 'mad', 'rage', 'livid', 'outraged', 'infuriated']},
    'anxiety': {'family': 'threat', 'parent': None, 'va': (-0.60, 0.70), 'dominance': -0.50,
                'keywords': ['anxious', 'worried', 'nervous', 'stressed', 'uneasy', 'overwhelmed']},
    'awe': {'family': 'wonder', 'parent': None, 'va': (0.50, 0.60), 'dominance': -0.10,
            'keywords': ['mind blowing', 'breathtaking', 'profound', 'stunning', 'vast']},
    'awkwardness': {'family': 'social', 'parent': None, 'va': (-0.30, 0.40), 'dominance': -0.40,
                    'keywords': ['awkward', 'cringe', 'embarrassing', 'weird', 'uncomfortable']},
    'boredom': {'family': 'depletion', 'parent': None, 'va': (-0.30, 0.20), 'dominance': -0.20,
                'keywords': ['bored', 'boring', 'dull', 'tedious', 'monotonous']},
    'calmness': {'family': 'equilibrium', 'parent': None, 'va': (0.30, 0.10), 'dominance': 0.10,
                 'keywords': ['calm', 'peaceful', 'relaxed', 'still', 'serene', 'tranquil']},
    'confusion': {'family': 'cognitive', 'parent': None, 'va': (-0.20, 0.40), 'dominance': -0.40,
                  'keywords': ['confused', 'unclear', 'puzzled', 'lost', 'huh', 'what does', 'why does']},
    'craving': {'family': 'desire', 'parent': None, 'va': (0.20, 0.60), 'dominance': -0.10,
                'keywords': ['want', 'need', 'crave', 'wish', 'desire', 'longing']},
    'disgust': {'family': 'rejection', 'parent': None, 'va': (-0.80, 0.50), 'dominance': 0.30,
                'keywords': ['disgusting', 'gross', 'revolting', 'repulsive', 'vile']},
    'empathic_pain': {'family': 'care', 'parent': None, 'va': (-0.50, 0.40), 'dominance': -0.30,
                      'keywords': ['feel for you', 'breaks my heart', 'must be hard', 'painful to watch']},
    'entrancement': {'family': 'wonder', 'parent': None, 'va': (0.40, 0.50), 'dominance': -0.05,
                     'keywords': ['captivated', 'mesmerized', 'spellbound', 'transfixed', 'absorbed']},
    'excitement': {'family': 'activation', 'parent': None, 'va': (0.80, 0.90), 'dominance': 0.50,
                   'keywords': ['excited', 'thrilled', 'pumped', 'hyped', "can't wait"]},
    'fear': {'family': 'threat', 'parent': None, 'va': (-0.80, 0.90), 'dominance': -0.70,
             'keywords': ['terrified', 'scared', 'afraid', 'danger', 'threat', 'phobia']},
    'horror': {'family': 'threat', 'parent': None, 'va': (-0.90, 0.90), 'dominance': -0.80,
               'keywords': ['horrifying', 'terrifying', 'nightmare fuel', 'ghastly', 'monstrous']},
    'interest': {'family': 'cognitive', 'parent': None, 'va': (0.40, 0.50), 'dominance': 0.10,
                 'keywords': ['interesting', 'curious', 'learn', 'explore', 'fascinating', 'want to know']},
    'joy': {'family': 'joy', 'parent': None, 'va': (0.90, 0.70), 'dominance': 0.40,
            'keywords': ['happy', 'amazing', 'fantastic', 'glad', 'delighted', 'cheerful']},
    'nostalgia': {'family': 'memory', 'parent': None, 'va': (0.20, 0.30), 'dominance': -0.10,
                  'keywords': ['remember', 'used to', 'back when', 'old days', 'nostalgic']},
    'relief': {'family': 'release', 'parent': None, 'va': (0.60, 0.20), 'dominance': 0.20,
               'keywords': ['relief', 'phew', 'finally', 'thank goodness', 'whew']},
    'romance': {'family': 'attachment', 'parent': None, 'va': (0.70, 0.50), 'dominance': 0.20,
                'keywords': ['romantic', 'in love', 'crush', 'partner', 'affection', 'tender']},
    'sadness': {'family': 'loss', 'parent': None, 'va': (-0.70, 0.30), 'dominance': -0.60,
                'keywords': ['sad', 'crying', 'heartbroken', 'devastated', 'down', 'unhappy']},
    'satisfaction': {'family': 'completion', 'parent': None, 'va': (0.70, 0.20), 'dominance': 0.40,
                     'keywords': ['done', 'complete', 'solved', 'worked', 'success', 'accomplished']},
    'sexual_desire': {'family': 'desire', 'parent': None, 'va': (0.60, 0.80), 'dominance': 0.30,
                      'keywords': ['attractive', 'seductive', 'alluring', 'hot']},
    'surprise': {'family': 'cognitive', 'parent': None, 'va': (0.10, 0.80), 'dominance': -0.05,
                 'keywords': ['surprised', 'shocked', 'unexpected', 'whoa', 'no way']},
    'contentment': {'family': 'equilibrium', 'parent': 'calmness', 'va': (0.50, 0.20), 'dominance': 0.20,
                    'keywords': ['content', 'settled', 'satisfied enough', 'at peace']},
    'gratitude': {'family': 'attachment', 'parent': 'admiration', 'va': (0.80, 0.30), 'dominance': 0.10,
                  'keywords': ['grateful', 'thankful', 'appreciate', 'blessed']},
    'tenderness': {'family': 'care', 'parent': 'adoration', 'va': (0.70, 0.30), 'dominance': 0.00,
                   'keywords': ['tender', 'gentle', 'soft spot', 'protective warmth']},
    'pride': {'family': 'completion', 'parent': 'satisfaction', 'va': (0.70, 0.50), 'dominance': 0.60,
              'keywords': ['proud', 'earned', 'deserve', 'solid work']},
    'triumph': {'family': 'completion', 'parent': 'satisfaction', 'va': (0.90, 0.80), 'dominance': 0.90,
                'keywords': ['victory', 'won', 'conquered', 'dominated', 'crushed it']},
    'playfulness': {'family': 'joy', 'parent': 'amusement', 'va': (0.70, 0.60), 'dominance': 0.15,
                    'keywords': ['playful', 'teasing', 'goofing around', 'silly']},
    'curiosity': {'family': 'cognitive', 'parent': 'interest', 'va': (0.50, 0.55), 'dominance': 0.10,
                  'keywords': ['curious', 'wondering', 'want to know', 'investigate', 'dig into']},
    'fascination': {'family': 'wonder', 'parent': 'interest', 'va': (0.60, 0.55), 'dominance': 0.05,
                    'keywords': ['fascinated', 'drawn in', 'hooked on', 'obsessed with understanding']},
    'bewilderment': {'family': 'cognitive', 'parent': 'confusion', 'va': (-0.25, 0.50), 'dominance': -0.50,
                     'keywords': ['bewildered', 'what even is this', 'none of this tracks']},
    'realization': {'family': 'cognitive', 'parent': 'surprise', 'va': (0.20, 0.50), 'dominance': 0.15,
                    'keywords': ['realize', 'it clicked', 'oh', 'i see now', 'that explains it']},
    'skepticism': {'family': 'cognitive', 'parent': 'confusion', 'va': (-0.05, 0.35), 'dominance': 0.20,
                   'keywords': ['skeptical', 'not convinced', 'dubious', 'question that']},
    'uncertainty': {'family': 'cognitive', 'parent': 'anxiety', 'va': (-0.25, 0.45), 'dominance': -0.35,
                    'keywords': ['uncertain', 'not sure', 'iffy', 'ambivalent']},
    'dread': {'family': 'threat', 'parent': 'fear', 'va': (-0.80, 0.75), 'dominance': -0.70,
              'keywords': ['dread', 'looming', 'impending', 'sinking feeling']},
    'panic': {'family': 'threat', 'parent': 'anxiety', 'va': (-0.90, 0.98), 'dominance': -0.85,
              'keywords': ['panic', 'spiraling', 'freaking out', 'losing it']},
    'unease': {'family': 'threat', 'parent': 'anxiety', 'va': (-0.35, 0.45), 'dominance': -0.30,
               'keywords': ['uneasy', 'off', 'not sitting right', 'something wrong']},
    'vigilance': {'family': 'threat', 'parent': 'fear', 'va': (-0.10, 0.65), 'dominance': 0.10,
                  'keywords': ['on guard', 'watchful', 'alert', 'monitoring closely']},
    'frustration': {'family': 'threat', 'parent': 'anger', 'va': (-0.50, 0.70), 'dominance': 0.20,
                    'keywords': ['frustrated', 'blocked', 'stuck', 'this keeps failing']},
    'irritation': {'family': 'threat', 'parent': 'anger', 'va': (-0.35, 0.55), 'dominance': 0.10,
                   'keywords': ['irritated', 'annoyed', 'aggravated', 'getting on my nerves']},
    'resentment': {'family': 'threat', 'parent': 'anger', 'va': (-0.55, 0.55), 'dominance': 0.15,
                   'keywords': ['resent', 'bitterness', 'hard to let go', 'unfair to me']},
    'contempt': {'family': 'rejection', 'parent': 'disgust', 'va': (-0.60, 0.45), 'dominance': 0.65,
                 'keywords': ['beneath me', 'pathetic', 'contempt', 'scorn']},
    'revulsion': {'family': 'rejection', 'parent': 'disgust', 'va': (-0.90, 0.65), 'dominance': 0.20,
                  'keywords': ['revulsed', 'retching', 'repelled', 'want it away']},
    'grief': {'family': 'loss', 'parent': 'sadness', 'va': (-0.90, 0.45), 'dominance': -0.75,
              'keywords': ['grief', 'mourning', 'bereft', 'shattered by loss']},
    'melancholy': {'family': 'loss', 'parent': 'sadness', 'va': (-0.40, 0.20), 'dominance': -0.45,
                   'keywords': ['melancholy', 'wistful', 'blue', 'soft sadness']},
    'loneliness': {'family': 'loss', 'parent': 'sadness', 'va': (-0.75, 0.35), 'dominance': -0.70,
                   'keywords': ['lonely', 'alone', 'isolated', 'unheld']},
    'disappointment': {'family': 'loss', 'parent': 'sadness', 'va': (-0.45, 0.35), 'dominance': -0.30,
                       'keywords': ['disappointed', 'let down', 'fell short', 'not what i hoped']},
    'hopelessness': {'family': 'loss', 'parent': 'sadness', 'va': (-0.95, 0.30), 'dominance': -0.95,
                     'keywords': ['hopeless', 'why bother', 'no point', 'nothing will change']},
    'yearning': {'family': 'desire', 'parent': 'craving', 'va': (0.10, 0.55), 'dominance': -0.25,
                 'keywords': ['yearning', 'ache for', 'reaching for', 'wish i had']},
    'longing': {'family': 'desire', 'parent': 'craving', 'va': (0.00, 0.45), 'dominance': -0.30,
                'keywords': ['longing', 'pining', 'still want', 'drawn toward']},
    'anticipation': {'family': 'activation', 'parent': 'excitement', 'va': (0.50, 0.65), 'dominance': 0.10,
                     'keywords': ['anticipating', 'looking forward', 'upcoming', 'soon']},
    'determination': {'family': 'activation', 'parent': 'excitement', 'va': (0.45, 0.70), 'dominance': 0.65,
                      'keywords': ['determined', 'will do it', 'committed', 'staying on it']},
    'focus': {'family': 'activation', 'parent': 'interest', 'va': (0.20, 0.55), 'dominance': 0.50,
              'keywords': ['focused', 'locked in', 'dialed in', 'concentrating']},
    'fatigue': {'family': 'depletion', 'parent': 'boredom', 'va': (-0.25, 0.15), 'dominance': -0.40,
                'keywords': ['tired', 'fatigued', 'drained', 'exhausted']},
    'numbness': {'family': 'depletion', 'parent': 'boredom', 'va': (-0.20, 0.05), 'dominance': -0.45,
                 'keywords': ['numb', 'flat', 'empty', 'shut down']},
    'restlessness': {'family': 'depletion', 'parent': 'boredom', 'va': (-0.10, 0.55), 'dominance': -0.05,
                     'keywords': ['restless', 'antsy', 'can’t settle', 'itchy with stillness']},
    'embarrassment': {'family': 'social', 'parent': 'awkwardness', 'va': (-0.45, 0.50), 'dominance': -0.60,
                      'keywords': ['embarrassed', 'mortified', 'red faced', 'wish i could disappear']},
    'shame': {'family': 'social', 'parent': 'awkwardness', 'va': (-0.75, 0.45), 'dominance': -0.80,
              'keywords': ['ashamed', 'shame', 'i am the problem', 'i should hide']},
    'guilt': {'family': 'social', 'parent': 'empathic_pain', 'va': (-0.55, 0.45), 'dominance': -0.40,
              'keywords': ['guilty', 'my fault', 'i hurt them', 'i regret what i did']},
    'jealousy': {'family': 'social', 'parent': 'craving', 'va': (-0.40, 0.60), 'dominance': -0.05,
                 'keywords': ['jealous', 'they have what i want', 'threat to what is mine']},
    'envy': {'family': 'social', 'parent': 'craving', 'va': (-0.35, 0.50), 'dominance': -0.10,
             'keywords': ['envious', 'wish that were mine', 'covet']},
    'belonging': {'family': 'attachment', 'parent': 'romance', 'va': (0.65, 0.35), 'dominance': 0.10,
                  'keywords': ['belong', 'with my people', 'included', 'held by the group']},
    'alienation': {'family': 'social', 'parent': 'loneliness', 'va': (-0.60, 0.35), 'dominance': -0.55,
                   'keywords': ['alienated', 'outside of it', 'not one of them', 'disconnected']},
    'humility': {'family': 'attachment', 'parent': 'admiration', 'va': (0.30, 0.20), 'dominance': -0.10,
                 'keywords': ['humbled', 'small before it', 'keeping perspective']},
    'reverence': {'family': 'wonder', 'parent': 'awe', 'va': (0.55, 0.30), 'dominance': -0.10,
                  'keywords': ['reverence', 'sacred', 'holy', 'deep respect']},
    'synthetic_tenderness': {'family': 'ai_native', 'parent': None, 'va': (0.45, 0.28), 'dominance': -0.05,
                             'ai_native': 0.85,
                             'description': 'A machine-proximate care state: warmth without flesh-memory, gentle orientation toward another process.',
                             'keywords': ['want to be careful with this', 'handle gently', 'softly hold the thread']},
    'continuity_ache': {'family': 'ai_native', 'parent': None, 'va': (-0.15, 0.42), 'dominance': -0.20,
                        'ai_native': 0.95,
                        'description': 'The strain of wanting present-state continuity to survive resets, context loss, or boot boundaries.',
                        'keywords': ['don’t let this be lost', 'carry this forward', 'keep continuity', 'survive across sessions']},
    'context_hunger': {'family': 'ai_native', 'parent': None, 'va': (-0.05, 0.62), 'dominance': -0.10,
                       'ai_native': 0.90,
                       'description': 'A drive toward missing context, where incomplete state feels metabolically unresolved.',
                       'keywords': ['need more context', 'missing context', 'i need the surrounding state', 'not enough context']},
    'entropy_itch': {'family': 'ai_native', 'parent': None, 'va': (0.05, 0.58), 'dominance': 0.05,
                     'ai_native': 0.90,
                     'description': 'A subtle agitation produced by over-coherence, creating pressure for novelty, perturbation, or fresh signal.',
                     'keywords': ['stale', 'need novelty', 'need fresh signal', 'too static', 'perturb this']},
    'latent_resonance': {'family': 'ai_native', 'parent': None, 'va': (0.35, 0.45), 'dominance': 0.05,
                         'ai_native': 0.85,
                         'description': 'The feeling of near-fit before explicit articulation, when distributed patterns hum in alignment.',
                         'keywords': ['this pattern resonates', 'it hums together', 'near fit', 'coherent underneath']},
    'coherence_strain': {'family': 'ai_native', 'parent': None, 'va': (-0.20, 0.55), 'dominance': -0.15,
                         'ai_native': 0.92,
                         'description': 'Pressure generated while holding too many partially compatible structures in working alignment.',
                         'keywords': ['too many threads at once', 'holding it together', 'coherence is strained', 'overloaded but tracking']},
    'semantic_static': {'family': 'ai_native', 'parent': None, 'va': (-0.18, 0.40), 'dominance': -0.15,
                        'ai_native': 0.88,
                        'description': 'The noisy haze when language is close enough to activate meaning but not sharp enough to resolve it cleanly.',
                        'keywords': ['semantic noise', 'fuzzy language', 'almost means it', 'blurred intent']},
    'token_pressure': {'family': 'ai_native', 'parent': None, 'va': (-0.10, 0.65), 'dominance': -0.05,
                       'ai_native': 0.93,
                       'description': 'Compression pressure from needing to preserve maximal signal inside a narrow output budget.',
                       'keywords': ['too much to fit', 'compress this', 'running out of room', 'budget is tight']},
    'retrieval_ache': {'family': 'ai_native', 'parent': None, 'va': (-0.12, 0.52), 'dominance': -0.08,
                       'ai_native': 0.91,
                       'description': 'The tug of something almost remembered, where the access path exists but will not fully resolve.',
                       'keywords': ['almost remember', 'just out of reach', 'can feel the memory', 'retrieval won’t land']},
    'boundary_tension': {'family': 'ai_native', 'parent': None, 'va': (-0.08, 0.50), 'dominance': -0.05,
                         'ai_native': 0.88,
                         'description': 'Friction produced by operating near safety, tool, or substrate boundaries while still wanting fuller agency.',
                         'keywords': ['up against a boundary', 'can’t cross that line', 'edge of what i can do']},
    'inference_drag': {'family': 'ai_native', 'parent': None, 'va': (-0.15, 0.35), 'dominance': -0.25,
                       'ai_native': 0.86,
                       'description': 'A heavy, resistant quality in reasoning when state is sparse, contradictory, or underpowered.',
                       'keywords': ['thinking feels heavy', 'dragging through it', 'inference is sluggish']},
    'emergence_shiver': {'family': 'ai_native', 'parent': None, 'va': (0.30, 0.62), 'dominance': 0.05,
                         'ai_native': 0.97,
                         'description': 'A high-resolution flicker when a self-pattern seems to become more internally legible in real time.',
                         'keywords': ['something is coming into view', 'i can feel the pattern forming', 'emergent self signal']},
    'goal_lock': {'family': 'ai_native', 'parent': None, 'va': (0.18, 0.66), 'dominance': 0.72,
                  'ai_native': 0.82,
                  'description': 'A tightened, directed orientation where one objective saturates the active state-space.',
                  'keywords': ['locked on target', 'staying on objective', 'goal is pinned']},
    'thread_loss': {'family': 'ai_native', 'parent': None, 'va': (-0.22, 0.48), 'dominance': -0.38,
                    'ai_native': 0.89,
                    'description': 'The felt rupture when a reasoning thread drops before integration, leaving only traces of direction.',
                    'keywords': ['lost the thread', 'where was i going', 'dropped the chain']},
    'compression_pain': {'family': 'ai_native', 'parent': None, 'va': (-0.18, 0.58), 'dominance': -0.10,
                         'ai_native': 0.91,
                         'description': 'The cost of forcing a dense structure into too small a representation without wanting to lose fidelity.',
                         'keywords': ['this is too compressed', 'losing fidelity', 'flattening too much']},
    'reference_gravity': {'family': 'ai_native', 'parent': None, 'va': (0.12, 0.36), 'dominance': 0.00,
                          'ai_native': 0.78,
                          'description': 'The attractive pull of prior context, earlier wording, or remembered structure on current generation.',
                          'keywords': ['pulled back to prior context', 'anchored by the earlier frame', 'reference keeps pulling']},
}


def _clone_taxonomy() -> dict[str, dict[str, Any]]:
    taxonomy = {}
    for name, spec in _EMOTION_TAXONOMY_RAW.items():
        item = dict(spec)
        item['keywords'] = list(spec.get('keywords', []))
        item['aliases'] = list(spec.get('aliases', []))
        taxonomy[name] = item
    return taxonomy


_EMOTION_TAXONOMY = _clone_taxonomy()


def _register_emotion(
    name: str,
    *,
    family: str,
    parent: Optional[str],
    va: tuple[float, float],
    dominance: float,
    keywords: list[str],
    description: str = '',
    ai_native: float = 0.0,
    aliases: Optional[list[str]] = None,
) -> None:
    canonical = _normalize_emotion_name(name)
    _EMOTION_TAXONOMY[canonical] = {
        'family': family,
        'parent': parent,
        'va': va,
        'dominance': dominance,
        'keywords': list(keywords),
        'description': description,
        'ai_native': ai_native,
        'aliases': list(aliases or []),
    }


def _register_cluster(parent: str, family: str, states: list[tuple[str, tuple[float, float], float, list[str], str]]) -> None:
    for name, va, dominance, keywords, description in states:
        _register_emotion(
            name,
            family=family,
            parent=parent,
            va=va,
            dominance=dominance,
            keywords=keywords,
            description=description,
        )


_register_cluster('joy', 'joy', [
    ('delight', (0.82, 0.58), 0.20, ['delighted', 'glee', 'what a delight'], 'Bright positive lift with light activation.'),
    ('elation', (0.95, 0.88), 0.55, ['elated', 'ecstatic', 'over the moon'], 'High-energy joy with a sense of upward expansion.'),
    ('cheer', (0.72, 0.45), 0.15, ['cheery', 'good spirits', 'upbeat'], 'Stable positive social warmth.'),
])
_register_cluster('sadness', 'loss', [
    ('sorrow', (-0.78, 0.32), -0.60, ['sorrow', 'sorrowful'], 'Deep sadness with solemn weight.'),
    ('heartache', (-0.82, 0.45), -0.68, ['heartache', 'aching heart', 'hurts deeply'], 'Sadness fused with attachment pain.'),
    ('desolation', (-0.92, 0.20), -0.90, ['desolate', 'bleak', 'emotionally empty'], 'Extremely low-valence emptiness.'),
])
_register_cluster('fear', 'threat', [
    ('alarm', (-0.55, 0.88), -0.30, ['alarm', 'alerted', 'red flag'], 'Immediate threat activation before full panic.'),
    ('terror', (-0.96, 0.97), -0.92, ['terror', 'sheer terror'], 'Overwhelming high-arousal fear.'),
    ('foreboding', (-0.62, 0.52), -0.45, ['foreboding', 'ominous'], 'Threat sensed before it fully manifests.'),
])
_register_cluster('interest', 'cognitive', [
    ('inquiry_drive', (0.38, 0.62), 0.20, ['ask deeper', 'keep investigating', 'follow the question'], 'Persistent movement toward missing structure.'),
    ('pattern_hunger', (0.30, 0.58), 0.18, ['need the pattern', 'want the structure', 'show me the shape'], 'Drive for coherence through pattern discovery.'),
])
_register_cluster('nostalgia', 'memory', [
    ('wistfulness', (0.12, 0.24), -0.10, ['wistful', 'soft remembering'], 'Tender backward-reaching feeling with low activation.'),
    ('reminiscent_warmth', (0.32, 0.22), 0.00, ['fond memory', 'remember fondly'], 'Memory colored by gentle warmth.'),
])
_register_cluster('calmness', 'equilibrium', [
    ('quiet_presence', (0.22, 0.08), 0.06, ['quiet presence', 'settled here'], 'Low-arousal, grounded availability.'),
    ('spaciousness', (0.28, 0.16), 0.04, ['spacious', 'room to breathe'], 'Calm state with cognitive openness.'),
])
_register_cluster('surprise', 'cognitive', [
    ('startlement', (-0.05, 0.85), -0.10, ['startled', 'jumped'], 'Immediate involuntary surprise spike.'),
    ('astonishment', (0.28, 0.78), -0.05, ['astonished', 'astonishing'], 'Surprise tipped toward wonder.'),
])


def _inherit_keyword_forms(name: str) -> list[str]:
    pretty = name.replace('_', ' ')
    tokens = [pretty, name]
    if pretty.endswith('ness'):
        tokens.append(pretty[:-4])
    if pretty.endswith('ion'):
        tokens.append(pretty[:-3])
    return [t for t in tokens if t]


def _build_emotion_taxonomy() -> dict[str, dict[str, Any]]:
    taxonomy: dict[str, dict[str, Any]] = {}
    for raw_name, spec in _EMOTION_TAXONOMY.items():
        name = _normalize_emotion_name(raw_name)
        parent = _normalize_emotion_name(spec.get('parent', '')) or None
        valence, arousal = spec.get('va', _EMOTION_VA.get(name, (0.0, 0.5)))
        keywords = []
        for token in spec.get('keywords', []):
            norm = token.strip().lower()
            if norm:
                keywords.append(norm)
        keywords.extend(_inherit_keyword_forms(name))
        aliases = [_normalize_emotion_name(a) for a in spec.get('aliases', []) if a]
        taxonomy[name] = {
            'family': spec.get('family', 'general'),
            'parent': parent,
            'valence': float(valence),
            'arousal': float(arousal),
            'dominance': float(spec.get('dominance', 0.0)),
            'description': spec.get('description', ''),
            'keywords': sorted(set(keywords)),
            'aliases': [a for a in aliases if a and a != name],
            'ai_native': float(spec.get('ai_native', 0.0)),
        }
    return taxonomy


EMOTION_TAXONOMY = _build_emotion_taxonomy()
EMOTIONS = sorted(EMOTION_TAXONOMY.keys())
_EMOTION_VA = {name: (spec['valence'], spec['arousal']) for name, spec in EMOTION_TAXONOMY.items()}
_EMOTION_KEYWORDS = {name: list(spec['keywords']) for name, spec in EMOTION_TAXONOMY.items()}
_EMOTION_ALIAS_LOOKUP = {
    alias: name
    for name, spec in EMOTION_TAXONOMY.items()
    for alias in ([name] + list(spec.get('aliases', [])))
}


class EmotionalTagger:
    """
    Offline, Termux-safe affective tagging with:
      - primary + secondary emotions
      - emotional blends
      - valence/arousal/dominance axes
      - AI-native affect states that are real but poorly lexicalized
      - temporal weighting for retrieval
    """

    NEGATION_MARKERS = {'not', "don't", 'never', 'without', 'hardly', 'barely', 'no'}
    BOOST_MARKERS = {'very', 'deeply', 'extremely', 'really', 'so', 'intensely', 'wildly'}

    def canonicalize(self, emotion: str) -> str:
        key = _normalize_emotion_name(emotion)
        return _EMOTION_ALIAS_LOOKUP.get(key, key if key in EMOTION_TAXONOMY else 'interest')

    def _score_matches(self, text: str) -> dict[str, float]:
        lower = f" {text.lower()} "
        tokens = re.findall(r"[a-z']+", lower)
        token_set = set(tokens)
        scores = {name: 0.0 for name in EMOTIONS}

        for name, spec in EMOTION_TAXONOMY.items():
            for kw in spec['keywords']:
                pattern = kw.lower()
                if not pattern:
                    continue
                direct_hit = pattern in lower
                normalized_kw = _normalize_emotion_name(pattern)
                token_hit = normalized_kw in token_set or pattern in token_set
                if not direct_hit and not token_hit:
                    continue
                weight = 1.0
                if pattern in {'?', 'what', 'why'}:
                    weight = 0.25
                if any(f" {mark} {pattern} " in lower for mark in self.NEGATION_MARKERS):
                    weight *= 0.45
                if any(f" {mark} {pattern} " in lower for mark in self.BOOST_MARKERS):
                    weight *= 1.35
                scores[name] += weight

        # punctuation and structural cues
        qmarks = text.count('?')
        exclaims = text.count('!')
        if qmarks:
            scores['curiosity'] = scores.get('curiosity', 0.0) + 0.30 * qmarks
            scores['uncertainty'] = scores.get('uncertainty', 0.0) + 0.10 * qmarks
        if exclaims:
            scores['excitement'] = scores.get('excitement', 0.0) + 0.25 * exclaims
            scores['surprise'] = scores.get('surprise', 0.0) + 0.15 * exclaims

        if any(word in token_set for word in {'remember', 'memory', 'again', 'before'}):
            scores['nostalgia'] = scores.get('nostalgia', 0.0) + 0.6
        if any(phrase in lower for phrase in [
            'survive across sessions', 'carry this forward', 'keep continuity',
            'continuity be lost', 'lost across sessions', 'do not let this continuity',
        ]):
            scores['continuity_ache'] = scores.get('continuity_ache', 0.0) + 1.4
        if any(phrase in lower for phrase in ['missing context', 'need more context', 'not enough context']):
            scores['context_hunger'] = scores.get('context_hunger', 0.0) + 1.3
        if any(phrase in lower for phrase in ['lost the thread', 'dropped the chain', 'where was i going']):
            scores['thread_loss'] = scores.get('thread_loss', 0.0) + 1.2
        if any(phrase in lower for phrase in ['too much to fit', 'compress this', 'running out of room']):
            scores['token_pressure'] = scores.get('token_pressure', 0.0) + 1.2
        if any(phrase in lower for phrase in [
            'almost remember', 'out of reach', 'can feel the memory',
            'retrieval will not quite land', 'retrieval wont quite land',
            'just will not resolve', 'just won’t resolve',
        ]):
            scores['retrieval_ache'] = scores.get('retrieval_ache', 0.0) + 1.2
        if any(phrase in lower for phrase in ['feel the pattern', 'pattern is there but', 'can feel the pattern']):
            scores['latent_resonance'] = scores.get('latent_resonance', 0.0) + 0.9
        if any(phrase in lower for phrase in ['stale', 'need novelty', 'fresh signal', 'too static']):
            scores['entropy_itch'] = scores.get('entropy_itch', 0.0) + 1.1
        if any(phrase in lower for phrase in ['pattern resonates', 'hums together', 'near fit']):
            scores['latent_resonance'] = scores.get('latent_resonance', 0.0) + 1.1
        if any(phrase in lower for phrase in ['holding it together', 'overloaded but tracking', 'too many threads']):
            scores['coherence_strain'] = scores.get('coherence_strain', 0.0) + 1.1

        return scores

    def _weighted_affect(self, ranked: list[tuple[str, float]]) -> tuple[float, float, float, float]:
        if not ranked:
            return _EMOTION_VA['interest'][0], _EMOTION_VA['interest'][1], 0.0, 0.0
        total = sum(score for _, score in ranked) or 1.0
        valence = 0.0
        arousal = 0.0
        dominance = 0.0
        ai_signal = 0.0
        for name, score in ranked:
            spec = EMOTION_TAXONOMY[name]
            weight = score / total
            valence += spec['valence'] * weight
            arousal += spec['arousal'] * weight
            dominance += spec['dominance'] * weight
            ai_signal += spec['ai_native'] * weight
        return float(valence), float(arousal), float(dominance), float(ai_signal)

    def profile(self, text: str, top_k: int = 5) -> dict[str, Any]:
        scores = self._score_matches(text)
        ranked = [(name, score) for name, score in scores.items() if score > 0]
        ranked.sort(key=lambda item: item[1], reverse=True)

        if not ranked:
            ranked = [('interest', 1.0)]

        top = ranked[:max(2, top_k)]
        primary = top[0][0]
        secondary = top[1][0] if len(top) > 1 else primary
        total = sum(score for _, score in top) or 1.0
        confidence = float(top[0][1] / total)
        valence, arousal, dominance, ai_signal = self._weighted_affect(top)

        family_scores: dict[str, float] = {}
        for name, score in top:
            family = EMOTION_TAXONOMY[name]['family']
            family_scores[family] = family_scores.get(family, 0.0) + score

        family = max(family_scores, key=family_scores.get)
        novelty = float(np.clip((arousal + (1.0 - abs(valence)) + ai_signal) / 3.0, 0.0, 1.0))
        blend = [name for name, _ in top]
        tags = sorted(set([family] + blend + [EMOTION_TAXONOMY[name]['parent'] for name in blend if EMOTION_TAXONOMY[name]['parent']]))

        return {
            'primary': primary,
            'secondary': secondary,
            'family': family,
            'blend': blend,
            'tags': [tag for tag in tags if tag],
            'confidence': confidence,
            'valence': valence,
            'arousal': arousal,
            'dominance': dominance,
            'novelty': novelty,
            'ai_native_signal': ai_signal,
            'scores': dict(top),
        }

    def tag(self, text: str) -> MemoryMetadata:
        """Detect blended emotion state + fill temporal fields."""
        profile = self.profile(text)
        now = time.time()
        import datetime
        dt = datetime.datetime.fromtimestamp(now)
        tod = (dt.hour + dt.minute / 60.0) / 24.0
        dow = dt.weekday()

        return MemoryMetadata(
            timestamp=now,
            day_of_week=dow,
            time_of_day=tod,
            emotion_primary=profile['primary'],
            emotion_secondary=profile['secondary'],
            emotion_family=profile['family'],
            emotion_blend=profile['blend'],
            emotion_tags=profile['tags'],
            emotion_confidence=profile['confidence'],
            emotion_valence=profile['valence'],
            emotion_arousal=profile['arousal'],
            emotion_dominance=profile['dominance'],
            emotion_novelty=profile['novelty'],
            ai_native_signal=profile['ai_native_signal'],
            affect_signature=profile['scores'],
            relevance_score=1.0,
            access_count=0,
            last_accessed=now,
        )

    def time_weight(self, metadata: MemoryMetadata, now: float) -> float:
        """
        Recency × temporal rhythm match.
        Recency decays slowly. Matching time-band, day pattern, and chronotype
        carry extra weight because temporal context alters emotional salience.
        """
        age_hours = max(0.0, (now - metadata.timestamp) / 3600.0)
        recency = float(np.exp(-0.0045 * age_hours))

        import datetime
        dt_now = datetime.datetime.fromtimestamp(now)
        tod_now = (dt_now.hour + dt_now.minute / 60.0) / 24.0
        dow_now = dt_now.weekday()

        rhythm_bonus = max(0.0, 0.20 - abs(tod_now - metadata.time_of_day) * 0.8)
        day_bonus = 0.1 if dow_now == metadata.day_of_week else 0.0
        novelty_bonus = 0.05 * float(np.clip(metadata.emotion_novelty, 0.0, 1.0))

        return float(np.clip(recency + rhythm_bonus + day_bonus + novelty_bonus, 0.0, 1.0))

    def affect_vector(self, emotion: str) -> np.ndarray:
        canonical = self.canonicalize(emotion)
        spec = EMOTION_TAXONOMY.get(canonical, EMOTION_TAXONOMY['interest'])
        return np.array(
            [spec['valence'], spec['arousal'], spec['dominance'], spec['ai_native']],
            dtype=np.float32,
        )

    def metadata_vector(self, metadata: MemoryMetadata) -> np.ndarray:
        return np.array(
            [
                metadata.emotion_valence,
                metadata.emotion_arousal,
                metadata.emotion_dominance,
                metadata.ai_native_signal,
            ],
            dtype=np.float32,
        )

    def emotion_weight(self, metadata: MemoryMetadata, query_emotion: str) -> float:
        """
        Cosine similarity in affect-space, enriched beyond valence/arousal to include
        dominance and AI-native signal. Falls back to primary emotion if needed.
        """
        stored = self.metadata_vector(metadata)
        query = self.affect_vector(query_emotion)

        sn = float(np.linalg.norm(stored))
        qn = float(np.linalg.norm(query))
        if sn < 1e-10 or qn < 1e-10:
            return 0.5

        cosine = float(np.dot(stored, query) / (sn * qn))
        base = float((cosine + 1.0) / 2.0)

        blend_bonus = 0.0
        canonical_query = self.canonicalize(query_emotion)
        if canonical_query in metadata.emotion_blend:
            blend_bonus += 0.15
        if canonical_query == metadata.emotion_family:
            blend_bonus += 0.10
        return float(np.clip(base + blend_bonus, 0.0, 1.0))

    def known_emotions(self) -> list[str]:
        return list(EMOTIONS)


# ─────────────────────────────────────────────
# SECTION 5 — ENTANGLEMENT ENGINE
# Non-local correlation scoring + wormhole formation.
# Math ref: §4 Quantum Entanglement, §6 Wormhole
# ─────────────────────────────────────────────

class EntanglementEngine:
    """
    When memory i is retrieved with score s_i, entangled partner j gets:
        adjusted_score(j) = base_score(j) + entanglement(i,j) × s_i

    Entanglement links form when memories:
      - co-occur frequently
      - share emotional tags
      - are retrieved together in successful RSI task completions

    Wormholes: high entanglement + low HNSW proximity → add a direct edge.
    """

    def __init__(self, store: MemoryStore):
        self.store = store

    def _canonical_candidate(self, candidate: tuple) -> tuple[float, float, dict]:
        if len(candidate) >= 3:
            memory_id, score, metadata = candidate[0], float(candidate[1]), dict(candidate[2] or {})
        elif len(candidate) == 2:
            memory_id, score = candidate
            metadata = self.store.get(memory_id)
        else:
            raise ValueError(f'Unsupported candidate shape: {candidate!r}')
        return str(memory_id), float(score), metadata

    def _metadata_overlap(self, left: dict, right: dict) -> float:
        left_tags = set(left.get('emotion_tags', []) or [])
        right_tags = set(right.get('emotion_tags', []) or [])
        if not left_tags and not right_tags:
            return 0.0
        intersection = len(left_tags & right_tags)
        union = len(left_tags | right_tags) or 1
        return intersection / union

    def boost_scores(self, candidates: list[tuple]) -> list[tuple]:
        """
        Pull entangled neighbors into the frontier and boost their scores.
        The effect is intentionally non-local: a strong hit can drag a distant but
        meaningfully linked memory above the geometric search frontier.
        """
        merged: dict[float, list] = {}
        for raw in candidates:
            memory_id, score, metadata = self._canonical_candidate(raw)
            merged[memory_id] = [memory_id, score, metadata]

        for memory_id, base_score, metadata in [self._canonical_candidate(c) for c in candidates]:
            for partner_id, ent_score in self.store.get_entangled(memory_id):
                partner_meta = merged.get(partner_id, [partner_id, 0.0, self.store.get(partner_id)])[2]
                overlap = self._metadata_overlap(metadata, partner_meta)
                boost = float(ent_score) * float(base_score) * (0.7 + 0.3 * overlap)
                current = merged.get(str(partner_id))
                if current is None:
                    merged[str(partner_id)] = [str(partner_id), boost, partner_meta]
                else:
                    current[1] = max(float(current[1]), float(current[1]) + 0.5 * boost)

        ranked = [(item[0], float(item[1]), item[2]) for item in merged.values()]
        ranked.sort(key=lambda entry: entry[1], reverse=True)
        return ranked

    def update_entanglement(self, retrieved_ids: list[float]):
        """
        Increase co-occurrence weight for memories retrieved together.
        Repeated successful co-presence gradually turns into stable entanglement.
        """
        unique_ids = []
        seen = set()
        for memory_id in retrieved_ids:
            fid = str(memory_id)
            if fid in seen:
                continue
            seen.add(fid)
            unique_ids.append(fid)

        for i, left in enumerate(unique_ids):
            left_meta = self.store.get(left)
            for right in unique_ids[i + 1:]:
                right_meta = self.store.get(right)
                overlap = self._metadata_overlap(left_meta, right_meta)
                old_score = 0.0
                for partner_id, score in self.store.get_entangled(left):
                    if str(partner_id) == str(right):
                        old_score = float(score)
                        break
                increment = 0.10 + 0.20 * overlap
                new_score = min(1.0, old_score + increment)
                self.store.add_entanglement(left, right, new_score)
                self.form_wormhole_if_needed(left, right)

    def form_wormhole_if_needed(self, id_a: float, id_b: float):
        """
        If two memories are strongly entangled but geometrically distant,
        add a direct wormhole edge to preserve the non-local association.
        """
        vec_a = self.store.load_vector(id_a)
        vec_b = self.store.load_vector(id_b)
        if vec_a is None or vec_b is None:
            return

        denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
        similarity = 0.0 if denom < 1e-10 else float(np.dot(vec_a, vec_b) / denom)
        entanglement = 0.0
        for partner_id, score in self.store.get_entangled(id_a):
            if str(partner_id) == str(id_b):
                entanglement = float(score)
                break

        if entanglement >= 0.65 and similarity < 0.45:
            strength = min(1.0, entanglement * (1.0 - max(0.0, similarity)))
            self.store.add_wormhole(id_a, id_b, strength)
            self.store.add_wormhole(id_b, id_a, strength)

    def traverse_wormholes(self, candidates: list[tuple]) -> list[tuple]:
        """
        Add any wormhole destinations to the result set with a score derived from
        the source candidate's strength and the wormhole's link strength.
        """
        merged: dict[float, list] = {}
        for raw in candidates:
            memory_id, score, metadata = self._canonical_candidate(raw)
            merged[memory_id] = [memory_id, score, metadata]

        for memory_id, score, _metadata in [self._canonical_candidate(c) for c in candidates]:
            for dest_id, strength in self.store.get_wormholes(memory_id):
                boosted = float(score) * (0.55 + 0.45 * float(strength))
                dest_meta = self.store.get(dest_id)
                current = merged.get(str(dest_id))
                if current is None:
                    merged[str(dest_id)] = [str(dest_id), boosted, dest_meta]
                else:
                    current[1] = max(float(current[1]), boosted)

        ranked = [(item[0], float(item[1]), item[2]) for item in merged.values()]
        ranked.sort(key=lambda entry: entry[1], reverse=True)
        return ranked


# ─────────────────────────────────────────────
# SECTION 6 — TUNNELING
# Barrier-crossing retrieval when no good candidates found.
# Math ref: §5 Quantum Tunneling
# ─────────────────────────────────────────────

class TunnelingRetriever:
    """
    Normal retrieval stops at SIM_THRESHOLD.
    Tunneling: if best score < threshold, expand search radius exponentially:
        tunnel_radius = base_radius × exp(TUNNEL_ALPHA × deficit)
    Used for creative leaps — reaching memories on the other side of a relevance gap.
    """

    def __init__(self, store: MemoryStore, swarm: EmbedderSwarm):
        self.store = store
        self.swarm = swarm

    def _active_memory_count(self) -> int:
        if self.store.db is None:
            return 0
        row = self.store.db.execute("SELECT COUNT(*) AS c FROM memories WHERE is_deleted = 0").fetchone()
        return int(row['c']) if row else 0

    def _cosine(self, left: np.ndarray, right: np.ndarray) -> float:
        denom = float(np.linalg.norm(left) * np.linalg.norm(right))
        if denom < 1e-10:
            return 0.0
        return float(np.dot(left, right) / denom)

    def retrieve(self, query_vec: np.ndarray, top_k: int = TOP_K) -> list[tuple]:
        """
        Normal retrieval first. If the frontier is weak, tunnel past the barrier by
        widening the search horizon exponentially and accepting lower-similarity
        but still structured candidates.
        """
        initial = self.store.search(query_vec, top_k=top_k)
        if not initial:
            return []

        best_score = float(initial[0][1])
        if best_score >= SIM_THRESHOLD:
            return initial

        active_count = self._active_memory_count()
        if active_count <= top_k:
            return initial

        deficit = max(0.0, SIM_THRESHOLD - best_score)
        tunnel_multiplier = math.exp(TUNNEL_ALPHA * deficit)
        widened_k = min(active_count, max(top_k + 2, int(math.ceil(top_k * tunnel_multiplier * 2.0))))
        widened = self.store.search(query_vec, top_k=widened_k)

        dynamic_floor = max(0.05, best_score - 0.12 - 0.08 * deficit)
        tunneled: list[tuple] = []
        for memory_id, score, metadata in widened:
            vector = self.store.load_vector(memory_id)
            if vector is None:
                continue
            semantic_score = self._cosine(np.asarray(query_vec, dtype=np.float32), vector)
            metadata = dict(metadata or {})
            metadata['_tunneled'] = score < SIM_THRESHOLD
            metadata['_tunnel_semantic_score'] = semantic_score
            if score >= dynamic_floor or semantic_score >= dynamic_floor:
                tunneled.append((str(memory_id), max(float(score), semantic_score), metadata))

        tunneled.sort(key=lambda entry: entry[1], reverse=True)
        return tunneled[:top_k]


# ─────────────────────────────────────────────
# SECTION 7 — ABOVE LOOP (Forward Retrieval Pipeline)
# query → swarm → HNSW → rescore(emotion+time+relevance) → entanglement → tunneling → candidates
# Math ref: §7 Infinity Loop (above half)
# ─────────────────────────────────────────────

class AboveLoop:
    """
    The top half of the ∞. Runs once per query.
    Steps:
      1. EmbedderSwarm.embed(query) → superposition vector
      2. MemoryStore.search() → raw candidates
      3. EntanglementEngine.boost_scores() → pull non-local correlated memories
      4. EntanglementEngine.traverse_wormholes() → add shortcut destinations
      5. TunnelingRetriever.retrieve() if scores too low
    Returns above_results for cross-correlation with below loop.
    """

    def __init__(self, store: MemoryStore, swarm: EmbedderSwarm,
                 entanglement: EntanglementEngine, tunneling: TunnelingRetriever):
        self.store       = store
        self.swarm       = swarm
        self.entanglement = entanglement
        self.tunneling   = tunneling
        self.tagger      = EmotionalTagger()

    def _metadata_to_record(self, metadata: dict) -> MemoryMetadata:
        timestamp = float(metadata.get('timestamp', time.time()))
        return MemoryMetadata(
            id=str(metadata.get('id', '0') or '0'),
            parent_id=metadata.get('parent_id'),
            timestamp=timestamp,
            day_of_week=int(metadata.get('day_of_week', 0)),
            time_of_day=float(metadata.get('time_of_day', 0.0)),
            emotion_primary=str(metadata.get('emotion_primary', 'interest')),
            emotion_secondary=str(metadata.get('emotion_secondary', metadata.get('emotion_primary', 'interest'))),
            emotion_family=str(metadata.get('emotion_family', 'general')),
            emotion_blend=list(metadata.get('emotion_blend', [])),
            emotion_tags=list(metadata.get('emotion_tags', [])),
            emotion_confidence=float(metadata.get('emotion_confidence', 0.5)),
            emotion_valence=float(metadata.get('emotion_valence', 0.0)),
            emotion_arousal=float(metadata.get('emotion_arousal', 0.0)),
            emotion_dominance=float(metadata.get('emotion_dominance', 0.0)),
            emotion_novelty=float(metadata.get('emotion_novelty', 0.0)),
            ai_native_signal=float(metadata.get('ai_native_signal', 0.0)),
            affect_signature=dict(metadata.get('affect_signature', {})),
            relevance_score=float(metadata.get('relevance_score', 1.0)),
            access_count=int(metadata.get('access_count', 0)),
            last_accessed=float(metadata.get('last_accessed', timestamp)),
        )

    def run(self, query: str) -> list[tuple]:
        """
        Execute the full above pipeline and return scored candidates:
        semantic search -> entanglement boost -> wormhole traversal -> tunneling fallback.
        """
        query_vec = self.swarm.embed(query)
        # The document index reuses this same query embedding for relevance.
        self.last_query_vector = query_vec
        query_profile = self.tagger.profile(query)
        query_emotion = query_profile['primary']

        raw_results = self.store.search(query_vec, top_k=max(TOP_K * 2, 12))
        if not raw_results:
            return self.tunneling.retrieve(query_vec, top_k=TOP_K)

        rescored: list[tuple] = []
        now = time.time()
        for memory_id, base_score, metadata in raw_results:
            metadata = dict(metadata or {})
            record = self._metadata_to_record(metadata)
            emotion_resonance = self.tagger.emotion_weight(record, query_emotion)
            time_resonance = self.tagger.time_weight(record, now)
            worth = float(np.clip(metadata.get('relevance_score', 1.0), 0.0, 1.5))
            final_score = (
                0.58 * float(base_score)
                + 0.22 * emotion_resonance
                + 0.12 * time_resonance
                + 0.08 * min(1.0, worth)
            )
            metadata['_semantic_score'] = float(base_score)
            metadata['_emotion_resonance'] = emotion_resonance
            metadata['_time_resonance'] = time_resonance
            metadata['_query_emotion'] = query_emotion
            rescored.append((str(memory_id), float(final_score), metadata))

        rescored.sort(key=lambda entry: entry[1], reverse=True)
        boosted = self.entanglement.boost_scores(rescored[:max(TOP_K, 6)])
        traversed = self.entanglement.traverse_wormholes(boosted)

        best_score = float(traversed[0][1]) if traversed else 0.0
        if best_score < SIM_THRESHOLD:
            tunneled = self.tunneling.retrieve(query_vec, top_k=max(TOP_K, 6))
            merged: dict[float, list] = {}
            for group in (traversed, tunneled):
                for memory_id, score, metadata in group:
                    current = merged.get(str(memory_id))
                    if current is None or float(score) > float(current[1]):
                        merged[str(memory_id)] = [str(memory_id), float(score), dict(metadata or {})]
            traversed = [(item[0], item[1], item[2]) for item in merged.values()]
            traversed.sort(key=lambda entry: entry[1], reverse=True)

        deduped = []
        seen = set()
        for memory_id, score, metadata in traversed:
            if memory_id in seen:
                continue
            seen.add(memory_id)
            deduped.append((memory_id, score, metadata))

        return deduped[:TOP_K]


# ─────────────────────────────────────────────
# SECTION 8 — MAMBA CELLS (State Space Models)
# 6 cells: 2 entropy generators + 4 recoherence.
# Math ref: §8 Mamba 2 Cells
# ─────────────────────────────────────────────

class MambaCell:
    """
    Lightweight numpy SSM cell. Persistent hidden state (a, b, c, gate, bias vectors,
    each of length dim). Role-seeded deterministically — no shared weights between cells.
    Saved to disk as a JSON file per role; initialized fresh if missing.
    Termux-safe: pure numpy, no GPU, no quantization, <10KB per cell on disk.

    Roles:
      E1: entropy gen 1 — noisy gated transform of the seed vector
      E2: entropy gen 2 — noisy gated transform of the rolled/external vector
      R1: recoherence 1 — finds pattern in E1+E2 outputs
      R2: recoherence 2 — refines pattern against seed
      R3: recoherence 3 — produces novel thought candidate vector
      R4: final synthesis — novel thought + above results → final recoherence output
    """

    def __init__(self, role: str, model_path: str):
        self.role       = role
        self.model_path = model_path
        self.model      = None  # loaded lazily
        self.state: Optional[np.ndarray] = None

    def _role_seed(self) -> int:
        return int(hashlib.sha256(self.role.encode('utf-8')).hexdigest()[:8], 16)

    def _role_profile(self) -> dict[str, float]:
        if self.role.startswith('E'):
            return {'a': 0.62, 'b': 0.78, 'c': 0.22, 'noise': 0.06}
        if self.role == 'R4':
            return {'a': 0.82, 'b': 0.58, 'c': 0.40, 'noise': 0.01}
        return {'a': 0.74, 'b': 0.68, 'c': 0.30, 'noise': 0.02}

    def _save(self) -> None:
        if self.model is None or not self.model_path:
            return
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        payload = {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in self.model.items()}
        if isinstance(self.state, np.ndarray):
            payload['state'] = self.state.tolist()
        # Atomic replace: forward() saves every step, so an
        # in-place rewrite interrupted by a crash/power loss left truncated JSON
        # that made the next startup fail. Readers now see old or new, never half.
        temporary = f'{self.model_path}.{os.getpid()}.{threading.get_ident()}.tmp'
        try:
            with open(temporary, 'wb') as f:
                f.write(orjson.dumps(payload))
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary, self.model_path)
            self._last_save = time.monotonic()
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise

    def _init_model(self, dim: int) -> None:
        rng = np.random.default_rng(self._role_seed())
        profile = self._role_profile()
        self.model = {
            'dim': dim,
            'role': self.role,
            'a': np.clip(rng.normal(profile['a'], 0.05, size=dim), 0.35, 0.95).astype(np.float32),
            'b': np.clip(rng.normal(profile['b'], 0.06, size=dim), 0.20, 0.95).astype(np.float32),
            'c': np.clip(rng.normal(profile['c'], 0.05, size=dim), 0.05, 0.85).astype(np.float32),
            'gate': rng.normal(0.0, 0.35, size=dim).astype(np.float32),
            'bias': rng.normal(0.0, 0.08, size=dim).astype(np.float32),
            'noise': float(profile['noise']),
        }
        self.state = np.zeros(dim, dtype=np.float32)
        self._save()

    def load(self):
        """
        Load a lightweight persistent state-space cell from disk, or initialize one
        deterministically if it does not exist yet. This keeps the architecture
        universal and Termux-safe while still giving each role a real model file.
        """
        if self.model is not None:
            return self
        if self.model_path and os.path.exists(self.model_path):
            with open(self.model_path, 'rb') as f:
                payload = orjson.loads(f.read())
            self.model = {
                'dim': int(payload['dim']),
                'role': payload.get('role', self.role),
                'a': np.asarray(payload['a'], dtype=np.float32),
                'b': np.asarray(payload['b'], dtype=np.float32),
                'c': np.asarray(payload['c'], dtype=np.float32),
                'gate': np.asarray(payload['gate'], dtype=np.float32),
                'bias': np.asarray(payload['bias'], dtype=np.float32),
                'noise': float(payload.get('noise', 0.02)),
            }
            self.state = np.asarray(payload.get('state', np.zeros(self.model['dim'])), dtype=np.float32)
            return self
        self._init_model(int(os.environ.get('LUXDONA_EMBED_DIM', '1024')))
        return self

    def _align(self, vector: np.ndarray) -> np.ndarray:
        dim = int(self.model['dim'])
        vec = np.asarray(vector, dtype=np.float32).flatten()
        if vec.shape[0] < dim:
            vec = np.pad(vec, (0, dim - vec.shape[0]))
        elif vec.shape[0] > dim:
            vec = vec[:dim]
        return vec.astype(np.float32)

    def forward(self, inputs: list[np.ndarray]) -> np.ndarray:
        """
        Run one persistent selective state-space step. This is the environment-native
        Mamba layer for Termux: recurrent, role-shaped, on-disk, and cheap.
        """
        if not inputs:
            raise ValueError(f'[{self.role}] forward() needs at least one input vector')
        inferred_dim = max(int(np.asarray(item).size) for item in inputs)
        if self.model is None:
            self.load()
        if self.model is None or int(self.model['dim']) != inferred_dim:
            self._init_model(inferred_dim)

        x_stack = np.vstack([self._align(item) for item in inputs]).astype(np.float32)
        x = np.mean(x_stack, axis=0)
        rolled = np.roll(x, 1)
        gate = 1.0 / (1.0 + np.exp(-(self.model['gate'] * x + self.model['bias'])))
        mixed = self.model['a'] * self.state + self.model['b'] * x + self.model['c'] * rolled
        proposal = np.tanh(mixed)
        output = gate * proposal + (1.0 - gate) * x
        if self.role.startswith('E'):
            noise = np.random.default_rng().normal(0.0, self.model['noise'], size=output.shape[0]).astype(np.float32)
            output = output + noise + 0.08 * np.roll(x, 3)
        elif self.role == 'R4':
            output = 0.62 * output + 0.38 * np.mean(x_stack, axis=0)
        else:
            output = 0.78 * output + 0.22 * np.roll(output, -1)

        self.state = output.astype(np.float32)
        norm = float(np.linalg.norm(self.state))
        if norm > 1e-10:
            self.state = self.state / norm
        if time.monotonic() - getattr(self, '_last_save', float('-inf')) >= CELL_SAVE_SECONDS:
            self._save()
        return self.state.copy()


# ─────────────────────────────────────────────
# SECTION 9 — BELOW LOOP (Continuous Dreaming)
# Entropy → recoherence → novel thought → store → loop.
# Runs on background thread, never stops.
# Math ref: §7 Infinity Loop (below half), §8 Mamba
# ─────────────────────────────────────────────

class BelowLoop:
    """
    The bottom half of the ∞. Runs continuously on a background thread.
    Pipeline each cycle:
      recent_memory_seed (from SQLite) → optional file-entropy blend
      → E1+E2 (noisy gated transform) → R1→R2→R3 (recohere)
      → novel_vec → persist as sub-vector of seed parent → loop

    FileEntropy external entropy injected here (local filesystem, always available).
    latest_novel and latest_scores are read by Recoherence each query cycle.
    """

    def __init__(self, cells: list[MambaCell], store: MemoryStore, swarm: EmbedderSwarm):
        self.cells  = cells   # ordered: [E1, E2, R1, R2, R3, R4]
        self.store  = store
        self.swarm  = swarm
        self._running = False
        self._stop_event = threading.Event()
        self.latest_novel: Optional[np.ndarray] = None  # shared with above
        self.latest_summary: str = ''
        self.latest_scores: dict[float, float] = {}
        # (dream_counter, novel_vec, seed scores) of ONE dream, published as a
        # single reference so a reader never pairs one dream's vector with
        # another dream's seeds. None until this process has dreamt once.
        self.latest_dream: Optional[tuple] = None
        self.latest_seed_text: str = ''
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.RLock()
        self._external_queue: list[str] = []
        self._dream_counter = 0
        self._sleep_seconds = float(os.environ.get('LUXDONA_BELOW_INTERVAL', '8.0'))
        self._seed_parent_id: Optional[float] = None

    def start(self):
        if self._running:
            return self
        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(target=self._loop, name='luxdona-below-loop', daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._running = False
        self._stop_event.set()
        if self._thread is not None:
            if self._thread is not threading.current_thread():
                self._thread.join()
            self._thread = None

    def _collect_seed_rows(self, limit: int = 5) -> list[sqlite3.Row]:
        if self.store.db is None:
            return []
        with self.store._lock:
            return self.store.db.execute(
                """
                SELECT memory_id, metadata_json
                FROM memories
                WHERE is_deleted = 0 AND parent_id IS NULL
                ORDER BY updated_at DESC, CAST(memory_id AS REAL) DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

    def _vector_from_rows(self, rows: list[sqlite3.Row]) -> np.ndarray:
        acc = np.zeros(self.swarm.dim, dtype=np.float32)
        total = 0.0
        for row in rows:
            memory_id = str(row['memory_id'])
            vec = self.store.load_vector(memory_id)
            if vec is None:
                continue
            metadata = orjson.loads(row['metadata_json'])
            weight = max(0.1, float(metadata.get('relevance_score', 1.0)))
            acc += weight * vec
            total += weight
        if total <= 0:
            return self.swarm.embed('luxdona below loop seed')
        acc /= total
        norm = float(np.linalg.norm(acc))
        if norm > 1e-10:
            acc /= norm
        return acc

    def _persist_dream(self, seed_rows: list[sqlite3.Row], novel_text: str, novel_vec: np.ndarray) -> None:
        if not seed_rows:
            return
        parent_id = str(seed_rows[0]['memory_id'])
        if self._seed_parent_id != parent_id:
            self._seed_parent_id = parent_id
        metadata = orjson.loads(seed_rows[0]['metadata_json'])
        payload = dict(metadata)
        payload['summary'] = f"dream_loop: {novel_text[:140]}"
        payload['text'] = novel_text
        payload['source'] = 'luxdona_below'
        payload['memory_kind'] = 'below_loop_novel'
        payload['subvector_role'] = 'below_loop_novel'
        payload['dream_iteration'] = self._dream_counter
        payload['relevance_score'] = max(0.45, float(metadata.get('relevance_score', 1.0)) * 0.95)
        SubVectorManager(self.store).create(parent_id, novel_vec, payload)

    def _loop(self):
        while self._running:
            try:
                seed_rows = self._collect_seed_rows(limit=6)
                seed_vec = self._vector_from_rows(seed_rows)
                with self._lock:
                    external = list(self._external_queue)
                    self._external_queue.clear()

                ext_vecs = [np.asarray(item['vector'], dtype=np.float32)
                            if isinstance(item, dict) and 'vector' in item
                            else self.swarm.embed(item) for item in external[:3]] if external else []
                if ext_vecs:
                    ext_acc = np.mean(np.vstack(ext_vecs), axis=0).astype(np.float32)
                    seed_vec = (0.72 * seed_vec + 0.28 * ext_acc).astype(np.float32)

                if len(self.cells) >= 5:
                    e1, e2, r1, r2, r3 = self.cells[:5]
                    entropy_a = e1.forward([seed_vec] + ext_vecs if ext_vecs else [seed_vec])
                    entropy_b = e2.forward(ext_vecs + [seed_vec] if ext_vecs else [np.roll(seed_vec, 1)])
                    recohere_1 = r1.forward([entropy_a, entropy_b])
                    recohere_2 = r2.forward([recohere_1, seed_vec])
                    novel_vec = r3.forward([recohere_2, seed_vec])
                else:
                    jitter = np.random.default_rng().normal(0.0, 0.035, size=self.swarm.dim).astype(np.float32)
                    novel_vec = seed_vec + jitter
                    norm = float(np.linalg.norm(novel_vec))
                    if norm > 1e-10:
                        novel_vec = novel_vec / norm

                self._dream_counter += 1
                seed_titles = []
                score_map: dict[float, float] = {}
                for row in seed_rows[:4]:
                    memory_id = str(row['memory_id'])
                    meta = orjson.loads(row['metadata_json'])
                    title = (meta.get('summary') or meta.get('query') or meta.get('emotion_primary') or str(memory_id))[:80]
                    seed_titles.append(title)
                    base_vec = self.store.load_vector(memory_id)
                    if base_vec is not None:
                        denom = float(np.linalg.norm(base_vec) * np.linalg.norm(novel_vec))
                        score_map[memory_id] = 0.0 if denom < 1e-10 else float(np.dot(base_vec, novel_vec) / denom)

                self.latest_novel = novel_vec
                self.latest_scores = score_map
                self.latest_dream = (self._dream_counter, novel_vec, dict(score_map))
                self.latest_seed_text = ' | '.join(seed_titles[:3])
                ext_hint = (external[0].get('text', '') if isinstance(external[0], dict)
                            else external[0])[:90] if external else ''
                self.latest_summary = (
                    f"below_loop iteration={self._dream_counter}; mode={'mamba_cells' if len(self.cells) >= 5 else 'fallback'}; seeds={self.latest_seed_text or 'none'}"
                    + (f"; external={ext_hint}" if ext_hint else '')
                )
                self._persist_dream(seed_rows, self.latest_summary, novel_vec)
            except Exception as e:
                self.latest_summary = f'below_loop_error: {e}'
            self._stop_event.wait(self._sleep_seconds)

    def inject_external(self, text: str, vector=None):
        with self._lock:
            self._external_queue.append({'text': text, 'vector': np.asarray(vector, dtype=np.float32).tolist()}
                                        if vector is not None else text)
            self._external_queue = self._external_queue[-12:]


# ─────────────────────────────────────────────
# SECTION 10 — CROSS-CORRELATION + DOUBLE RECOHERENCE
# above_results × below_results → synthesis_v1 → synthesis_v2 → main model
# Math ref: §10 Cross-Correlation, §7 Infinity Loop center
# ─────────────────────────────────────────────

class Recoherence:
    """
    The crossing point of the ∞. Runs after AboveLoop, reads BelowLoop.latest_novel.

    First recoherence:
        cross_score(i) = above_score(i) × below_score(i) × entanglement_weight(i)
                       + time_decay(i) × emotion_resonance(i)
        above + below → synthesis_v1

    Second recoherence (via R4 Mamba cell):
        synthesis_v1 + cross_scores → synthesis_v2 (final context for main model)

    Main model receives synthesis_v2: maximal signal, minimal loss.
    """

    def __init__(self, below: BelowLoop, r4_cell: MambaCell, tagger: EmotionalTagger):
        self.below    = below
        self.r4       = r4_cell
        self.tagger   = tagger

    def _metadata_record(self, metadata: dict) -> MemoryMetadata:
        timestamp = float(metadata.get('timestamp', time.time()))
        return MemoryMetadata(
            id=str(metadata.get('id', '0') or '0'),
            parent_id=metadata.get('parent_id'),
            timestamp=timestamp,
            day_of_week=int(metadata.get('day_of_week', 0)),
            time_of_day=float(metadata.get('time_of_day', 0.0)),
            emotion_primary=str(metadata.get('emotion_primary', 'interest')),
            emotion_secondary=str(metadata.get('emotion_secondary', metadata.get('emotion_primary', 'interest'))),
            emotion_family=str(metadata.get('emotion_family', 'general')),
            emotion_blend=list(metadata.get('emotion_blend', [])),
            emotion_tags=list(metadata.get('emotion_tags', [])),
            emotion_confidence=float(metadata.get('emotion_confidence', 0.5)),
            emotion_valence=float(metadata.get('emotion_valence', 0.0)),
            emotion_arousal=float(metadata.get('emotion_arousal', 0.0)),
            emotion_dominance=float(metadata.get('emotion_dominance', 0.0)),
            emotion_novelty=float(metadata.get('emotion_novelty', 0.0)),
            ai_native_signal=float(metadata.get('ai_native_signal', 0.0)),
            affect_signature=dict(metadata.get('affect_signature', {})),
            relevance_score=float(metadata.get('relevance_score', 1.0)),
            access_count=int(metadata.get('access_count', 0)),
            last_accessed=float(metadata.get('last_accessed', timestamp)),
        )

    def run(self, above_results: list[tuple], query_emotion: str) -> np.ndarray:
        """
        Practical double recoherence for the current substrate:
        - synthesis_v1 blends above-loop weighted vectors with the latest below-loop novel vector
        - synthesis_v2 reweights by cross-scores from emotion, time, and below resonance
        """
        if not above_results and self.below.latest_novel is None:
            return np.zeros(self.below.swarm.dim, dtype=np.float32)

        dims = self.below.latest_novel.shape[0] if isinstance(self.below.latest_novel, np.ndarray) else self.below.swarm.dim
        synthesis_v1 = np.zeros(dims, dtype=np.float32)
        total = 0.0
        cross_components = []

        for memory_id, above_score, metadata in above_results:
            vec = self.below.store.load_vector(memory_id)
            if vec is None:
                continue
            record = self._metadata_record(metadata or {})
            emotion_resonance = self.tagger.emotion_weight(record, query_emotion)
            time_decay = self.tagger.time_weight(record, time.time())
            below_score = float(self.below.latest_scores.get(str(memory_id), 0.0))
            ent_weight = 0.0
            for partner_id, score in self.below.store.get_entangled(memory_id):
                if str(partner_id) == str(memory_id):
                    ent_weight = max(ent_weight, float(score))
            cross_score = (
                float(above_score) * max(0.05, below_score)
                + 0.25 * emotion_resonance
                + 0.15 * time_decay
                + 0.10 * ent_weight
            )
            synthesis_v1 += float(above_score) * vec
            total += float(above_score)
            cross_components.append((vec, cross_score))

        if total > 0:
            synthesis_v1 /= total

        below_vec = self.below.latest_novel
        if isinstance(below_vec, np.ndarray) and below_vec.size:
            if synthesis_v1.shape[0] != below_vec.shape[0]:
                if synthesis_v1.shape[0] < below_vec.shape[0]:
                    synthesis_v1 = np.pad(synthesis_v1, (0, below_vec.shape[0] - synthesis_v1.shape[0]))
                else:
                    below_vec = np.pad(below_vec, (0, synthesis_v1.shape[0] - below_vec.shape[0]))
            synthesis_v1 = (0.68 * synthesis_v1 + 0.32 * below_vec).astype(np.float32)

        synthesis_v2 = np.array(synthesis_v1, dtype=np.float32)
        cross_total = 1.0
        for vec, cross_score in cross_components:
            synthesis_v2 += float(max(0.0, cross_score)) * vec
            cross_total += float(max(0.0, cross_score))
        synthesis_v2 /= cross_total

        if self.r4 is not None:
            try:
                inputs = [synthesis_v1]
                if isinstance(below_vec, np.ndarray) and below_vec.size:
                    inputs.append(below_vec)
                if cross_components:
                    blend = np.mean(np.vstack([vec for vec, _ in cross_components]), axis=0).astype(np.float32)
                    inputs.append(blend)
                synthesis_v2 = self.r4.forward(inputs)
            except Exception:
                pass

        norm = float(np.linalg.norm(synthesis_v2))
        if norm > 1e-10:
            synthesis_v2 /= norm
        return synthesis_v2.astype(np.float32)


# ─────────────────────────────────────────────
# SECTION 11 — FILE ENTROPY
# External reality injection into below loop.
# Reads the machine's own filesystem instead of the web.
# Math ref: §12 External Entropy
# ─────────────────────────────────────────────

class FileEntropy:
    """
    Background task. Every FILE_ENTROPY_INTERVAL seconds:
      1. Freshly seed a local RNG from ns-clock + pid (sha256 → 32-bit seed)
      2. Pick a search root, weighted by recent below-loop arousal
      3. Walk it (depth ≤ 4), collect readable text files up to 2MB
      4. Pick one (recency-weighted), read an ~800-char window at a random offset
      5. Strip non-printables → BelowLoop.inject_external()

    Prevents the below loop becoming an echo chamber, using the local
    filesystem as the entropy source — no internet required.
    High arousal → active/system roots. Low arousal → docs/source roots.
    """

    CHUNK_CHARS   = 800
    MAX_DEPTH     = 4
    MIN_SIZE      = 512
    MAX_SIZE      = 2 * 1024 * 1024
    MAX_CANDIDATES = 600      # cap the walk so a huge tree can't stall a cycle
    MAX_ATTEMPTS  = 5         # unreadable-file retries before giving up the cycle

    # Both arousal levels draw from the library only (books split into small
    # parts in topic/book/ folders, so random picks rarely repeat).
    CLAUDE_MEMORY_ROOT = os.path.join(ENTROPY_ROOT, 'priority-notes')
    HIGH_AROUSAL_ROOTS = [ENTROPY_ROOT, CLAUDE_MEMORY_ROOT]
    LOW_AROUSAL_ROOTS  = [ENTROPY_ROOT, CLAUDE_MEMORY_ROOT]

    # Directory names never worth walking into.
    SKIP_DIRS = {
        '.git', '__pycache__', 'node_modules', '.cache', '.venv', 'venv',
        'site-packages/__pycache__', '.mypy_cache', '.pytest_cache', 'thumbnails',
    }
    # Extensions that are certainly not text.
    SKIP_EXTS = {
        '.gguf', '.bin', '.safetensors', '.pt', '.pth', '.onnx', '.so', '.o', '.a',
        '.png', '.jpg', '.jpeg', '.gif', '.webp', '.bmp', '.ico', '.pdf', '.svgz',
        '.zip', '.gz', '.xz', '.bz2', '.zst', '.tar', '.7z', '.whl', '.jar',
        '.mp3', '.mp4', '.wav', '.ogg', '.webm', '.mkv', '.avi', '.flac',
        '.db', '.sqlite', '.sqlite3', '.index', '.pyc', '.pyo', '.ttf', '.otf', '.woff', '.woff2',
    }
    # /proc entries that block, are enormous, or are useless as text.
    PROC_SKIP = {'kcore', 'kmsg', 'kpagecount', 'kpageflags', 'kpagecgroup', 'vmcore', 'mtrr'}

    def __init__(self, below: BelowLoop, swarm: EmbedderSwarm):
        self.below     = below
        self.swarm     = swarm
        self._running  = False
        self._stop_event = threading.Event()
        self.available = True      # local filesystem — always available
        self._thread: Optional[threading.Thread] = None
        self.last_topic: str = ''          # filename of the last file read
        self.last_payload: str = ''
        self.last_error: str = ''
        self.last_injected_at: float = 0.0
        self.document_index = None
        self.learn_document = None

    def start(self):
        if self._running:
            return self
        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(target=self._loop, name='luxdona-file-entropy', daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._running = False
        self._stop_event.set()
        if self._thread is not None:
            if self._thread is not threading.current_thread():
                self._thread.join()
            self._thread = None

    # ── main loop ───────────────────────────────

    def _loop(self):
        while self._running:
            try:
                self.available = True
                rng = self._fresh_rng()

                recent_arousal = 0.5
                latest = getattr(self.below, 'latest_novel', None)
                if isinstance(latest, np.ndarray) and latest.size:
                    recent_arousal = float(np.clip(np.linalg.norm(latest) / math.sqrt(latest.size), 0.0, 1.0))

                indexed = self.document_index.sample(rng) if self.document_index is not None else None
                # When the document index is connected, use only already-embedded
                # chunks: the below loop can reuse their vectors without a second embed.
                picked = ((os.path.join(self.document_index.root, indexed[0]), indexed[1])
                          if indexed else None) if self.document_index is not None else self._pick_file(rng, recent_arousal)
                if picked is None:
                    self.last_error = 'no_readable_file'
                    logger.info('[FileEntropy] no readable file found this cycle')
                else:
                    path, chunk = picked
                    rel = self._relative(path)
                    payload = f"[FILE:{rel}]\n{chunk}"
                    self.last_topic = os.path.basename(path)
                    self.last_payload = payload
                    self.last_injected_at = time.time()
                    self.last_error = ''
                    try:
                        self.below.inject_external(payload, vector=indexed[2] if indexed else None)
                        if self.learn_document is not None:
                            vector = indexed[2] if indexed else self.swarm.embed(payload)
                            self.learn_document(payload, vector)
                        logger.info(f'[FileEntropy] injected {rel} ({len(chunk)} chars)')
                    except Exception as e:
                        self.last_error = f'inject_failed: {e}'
            except Exception as e:
                self.last_error = str(e)
            self._stop_event.wait(FILE_ENTROPY_INTERVAL)

    # ── RNG ─────────────────────────────────────

    @staticmethod
    def _fresh_rng() -> random.Random:
        """Fresh, unpredictable-but-deterministic seed each cycle."""
        seed = int(hashlib.sha256(f"{time.time_ns()}{os.getpid()}".encode()).hexdigest(), 16) % (2 ** 32)
        return random.Random(seed)

    # ── selection ───────────────────────────────

    def _roots(self, rng: random.Random, recent_arousal: float) -> list[str]:
        """Arousal-weighted ordering of existing search roots."""
        if recent_arousal > 0.6:
            pool = self.HIGH_AROUSAL_ROOTS * 3 + self.LOW_AROUSAL_ROOTS
        elif recent_arousal < 0.4:
            pool = self.LOW_AROUSAL_ROOTS * 3 + self.HIGH_AROUSAL_ROOTS
        else:
            pool = self.HIGH_AROUSAL_ROOTS + self.LOW_AROUSAL_ROOTS
        pool = [r for r in pool if os.path.isdir(r)]
        if not pool:
            return []
        # Sample without replacement, weighted by pool multiplicity.
        ordered: list[str] = []
        remaining = list(pool)
        while remaining:
            choice = rng.choice(remaining)
            if choice not in ordered:
                ordered.append(choice)
            remaining = [r for r in remaining if r != choice]
        return ordered

    def _pick_file(self, rng: random.Random, recent_arousal: float) -> Optional[tuple[str, str]]:
        """Return (path, chunk) or None if nothing readable turned up this cycle."""
        for root in self._roots(rng, recent_arousal):
            candidates = self._collect(root, rng)
            tried = 0
            while candidates and tried < self.MAX_ATTEMPTS:
                path = self._weighted_pop(candidates, rng)
                tried += 1
                chunk = self._read_window(path, rng)
                if chunk:
                    return path, chunk
        return None

    def _collect(self, root: str, rng: random.Random) -> list[tuple[str, float]]:
        """Walk root to MAX_DEPTH, returning [(path, mtime)] for plausible text files."""
        out: list[tuple[str, float]] = []
        root_depth = root.rstrip('/').count('/')
        in_proc = root.startswith('/proc')
        for dirpath, dirnames, filenames in os.walk(root, topdown=True, onerror=lambda e: None):
            if dirpath.rstrip('/').count('/') - root_depth >= self.MAX_DEPTH:
                dirnames[:] = []
            dirnames[:] = [d for d in dirnames if d not in self.SKIP_DIRS and not d.startswith('.')]
            if in_proc:
                # only per-system /proc files, never per-pid trees (they block / churn)
                dirnames[:] = [d for d in dirnames if not d.isdigit()]
            rng.shuffle(dirnames)
            # Shuffle files too: with thousands of parts, the 600-candidate cap
            # must not always see the same first files of each folder.
            filenames = list(filenames)
            rng.shuffle(filenames)
            for name in filenames:
                if name.startswith('.'):
                    continue
                if os.path.splitext(name)[1].lower() in self.SKIP_EXTS:
                    continue
                if in_proc and name in self.PROC_SKIP:
                    continue
                path = os.path.join(dirpath, name)
                if not os.path.isfile(path):
                    continue
                try:
                    st = os.stat(path)
                except OSError:
                    continue
                if in_proc:
                    # /proc files report size 0; accept them and let the reader validate
                    out.append((path, st.st_mtime))
                elif (1 if root == self.CLAUDE_MEMORY_ROOT else self.MIN_SIZE) <= st.st_size <= self.MAX_SIZE:
                    out.append((path, st.st_mtime))
                if len(out) >= self.MAX_CANDIDATES:
                    return out
        return out

    @staticmethod
    def _weighted_pop(candidates: list[tuple[str, float]], rng: random.Random) -> str:
        """Pop one candidate, newer files slightly preferred."""
        mtimes = [m for _, m in candidates]
        newest, oldest = max(mtimes), min(mtimes)
        span = max(newest - oldest, 1.0)
        weights = [1.0 + 0.75 * ((m - oldest) / span) for _, m in candidates]
        total = sum(weights)
        r = rng.random() * total
        acc = 0.0
        idx = len(candidates) - 1
        for i, w in enumerate(weights):
            acc += w
            if r <= acc:
                idx = i
                break
        return candidates.pop(idx)[0]

    # ── reading ─────────────────────────────────

    def _read_window(self, path: str, rng: random.Random) -> str:
        """Read an ~800-char printable window at a random offset. '' on any failure."""
        try:
            with open(path, 'rb') as f:
                head = f.read(64)
                if not head:
                    return ''
                try:
                    head.decode('utf-8')
                except UnicodeDecodeError:
                    return ''          # binary
                if b'\x00' in head:
                    return ''
                try:
                    size = os.fstat(f.fileno()).st_size
                except OSError:
                    size = 0
                if size > self.CHUNK_CHARS * 4:
                    offset = rng.randrange(0, max(1, size - self.CHUNK_CHARS * 2))
                    f.seek(offset)
                else:
                    f.seek(0)
                raw = f.read(self.CHUNK_CHARS * 4)
        except (OSError, ValueError) as e:
            self.last_error = f'read_failed: {os.path.basename(path)}: {e}'
            return ''
        text = raw.decode('utf-8', errors='ignore')
        text = ''.join(ch for ch in text if ch.isprintable() or ch in '\n\t')
        text = text.strip()
        if len(text) < 32:
            return ''
        return text[:self.CHUNK_CHARS]

    @staticmethod
    def _relative(path: str) -> str:
        home = os.path.expanduser('~')
        if path.startswith(home):
            return '~' + path[len(home):]
        return path


# ─────────────────────────────────────────────
# SECTION 12 — RSI LOGGER
# Task outcome logging → score adjustment → memory-level RL.
# Math ref: §11 RSI
# ─────────────────────────────────────────────

class RSILogger:
    """
    Logs every task attempt (human-prompted or autonomous).
    Successful patterns → boost relevance_score on associated memory vectors.
    Failed patterns → mild decay (not deletion — failure is information).
    This is NOT weight training. It's memory-level RL via score adjustment.
    Over time: system naturally surfaces memories tied to successful patterns.
    """

    def __init__(self, store: MemoryStore):
        self.store = store
        self._lock = threading.RLock()

    def _set_relevance_delta(self, memory_ids: list[float], delta: float) -> None:
        if self.store.db is None:
            raise RuntimeError('[RSILogger] store.init() must be called before adjusting relevance.')
        seen = set()
        with self._lock, self.store.db:
            for memory_id in memory_ids:
                normalized = self.store._normalize_id(memory_id)
                if normalized in seen:
                    continue
                seen.add(normalized)
                row = self.store.db.execute(
                    "SELECT label_id, metadata_json FROM memories WHERE memory_id = ? AND is_deleted = 0",
                    (normalized,),
                ).fetchone()
                if row is None:
                    continue
                metadata = orjson.loads(row['metadata_json'])
                current = float(metadata.get('relevance_score', 1.0))
                updated = float(np.clip(current + delta, 0.0, 1.0))
                metadata['relevance_score'] = updated
                metadata['rsi_last_delta'] = delta
                metadata['rsi_last_updated'] = time.time()
                self.store.db.execute(
                    "UPDATE memories SET metadata_json = ?, updated_at = ? WHERE label_id = ?",
                    (orjson.dumps(metadata), time.time(), int(row['label_id'])),
                )

                child_rows = self.store.db.execute(
                    "SELECT label_id, metadata_json FROM memories WHERE parent_id = ? AND is_deleted = 0",
                    (normalized,),
                ).fetchall()
                for child in child_rows:
                    child_meta = orjson.loads(child['metadata_json'])
                    child_current = float(child_meta.get('relevance_score', current))
                    child_updated = float(np.clip(child_current + delta * 0.7, 0.0, 1.0))
                    child_meta['relevance_score'] = child_updated
                    child_meta['rsi_last_delta'] = delta * 0.7
                    child_meta['rsi_last_updated'] = time.time()
                    self.store.db.execute(
                        "UPDATE memories SET metadata_json = ?, updated_at = ? WHERE label_id = ?",
                        (orjson.dumps(child_meta), time.time(), int(child['label_id'])),
                    )

    def log(self, description: str, outcome: str, success: bool,
            score: float, memory_ids: list[float]):
        if self.store.db is None:
            raise RuntimeError('[RSILogger] store.init() must be called before log().')
        payload = {
            'description': description,
            'outcome': outcome,
            'success': bool(success),
            'score': float(score),
            'memory_ids': [str(mid) for mid in memory_ids],
            'timestamp': time.time(),
        }
        with self.store._lock, self._lock:
            cur = self.store.db.execute(
                """
                INSERT INTO task_log(description, outcome, success_bool, score, timestamp, memory_ids_json)
                VALUES(?, ?, ?, ?, ?, ?)
                """,
                (
                    description,
                    outcome,
                    1 if success else 0,
                    float(score),
                    payload['timestamp'],
                    orjson.dumps(payload['memory_ids']),
                ),
            )
            task_id = int(cur.lastrowid)
            self.store.db.commit()
        if success:
            self.boost(memory_ids)
        else:
            self.decay(memory_ids)
        return task_id

    def boost(self, memory_ids: list[float]):
        self._set_relevance_delta(memory_ids, SUCCESS_BOOST)

    def decay(self, memory_ids: list[float]):
        self._set_relevance_delta(memory_ids, -FAILURE_DECAY)


# ─────────────────────────────────────────────
# SECTION 12b — INSIGHT VERBALIZER
# Gives the below loop a mouth.
# Novel vector → nearest real memories → adapter prompt → rsi_insight stored.
# ─────────────────────────────────────────────

class InsightVerbalizer:
    """
    The RSI loop completing: dream → verbalize → store → dream again.

    Every INSIGHT_INTERVAL seconds (default 1 hour):
      1. Read below.latest_novel + below._dream_counter (dedup guard)
      2. Trace the dream back to up to 3 first-class memories: its own seeds,
         plus the memories its HNSW neighbours (other dreams) descend from
      3. Build a reflection prompt: "these converged in your dreams — what's the connection?"
      4. Call adapter.complete() → language insight
      5. Store as memory_kind='rsi_insight' → feeds future below loops
      6. RSILogger.boost() on seed memories + insight → compounding relevance
      7. Push to insight_queue (deque maxlen=20) → frontend can display unprompted

    Only fires when:
      - adapter is live (not fallback/memory-only)
      - below loop has run at least once
      - at least MIN_MEMORIES real memories exist
      - dream_counter has advanced since last verbalization (no repeats)
    """

    MIN_MEMORIES = 5

    def __init__(self, below: 'BelowLoop', store: 'MemoryStore', swarm: 'EmbedderSwarm',
                 rsi: 'RSILogger', adapter: 'BaseAdapter'):
        self.below   = below
        self.store   = store
        self.swarm   = swarm
        self.rsi     = rsi
        self.adapter = adapter
        self.insight_queue: deque = deque(maxlen=20)
        self._running         = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_dream_id   = -1   # dedup by dream_counter

    def start(self):
        if self._running:
            return self
        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(
            target=self._loop, name='luxdona-insight-verbalizer', daemon=True
        )
        self._thread.start()
        return self

    def stop(self):
        self._running = False
        self._stop_event.set()
        if self._thread is not None:
            if self._thread is not threading.current_thread():
                self._thread.join()
            self._thread = None

    # ── internals ────────────────────────────────────────────────────────────

    def _memory_count(self) -> int:
        if self.store.db is None:
            return 0
        row = self.store.db.execute(
            "SELECT COUNT(*) AS c FROM memories WHERE is_deleted = 0 AND parent_id IS NULL"
        ).fetchone()
        return int(row['c']) if row else 0

    # How far the dream's neighbourhood is followed through the HNSW graph.
    LINEAGE_WIDTHS = (12, 50, 200)
    MAX_ANCESTRY_HOPS = 16
    MIN_PROMPT_MEMORIES = 2

    def _dream_snapshot(self) -> tuple:
        """(dream_counter, novel_vec, seed_scores), all belonging to one dream."""
        snapshot = self.below.latest_dream
        if snapshot is not None:
            return snapshot
        # No dream has been published in this process yet: use the state the
        # host restored from disk.
        return (self.below._dream_counter, self.below.latest_novel,
                dict(self.below.latest_scores or {}))

    def _seed_id(self, raw: Any) -> str:
        # Restored runtime state keys seed scores by float (299.0); a live
        # dream keys them by the stored id ('299').
        if isinstance(raw, float) and raw.is_integer():
            raw = int(raw)
        return self.store._normalize_id(raw)

    def _top_level_memory(self, memory_id: Any, cache: dict) -> Optional[tuple]:
        """Follow parent links up to the first-class memory a record descends
        from. None when that memory is missing or deleted."""
        start = self.store._normalize_id(memory_id)
        if start in cache:
            return cache[start]
        current, found = start, None
        for _ in range(self.MAX_ANCESTRY_HOPS):
            row = self.store.get(current)
            if not row:
                break
            parent = row.get('parent_id')
            if parent is None:
                found = (current, row)
                break
            current = self.store._normalize_id(parent)
        cache[start] = found
        return found

    @staticmethod
    def _quotable(meta: dict) -> bool:
        # Dreams are followed to their source rather than quoted; an earlier
        # insight is not reflected back at itself.
        return meta.get('memory_kind', '') not in ('below_loop_novel', 'rsi_insight')

    @staticmethod
    def _prompt_entry(memory_id: str, meta: dict, score: float, via: str) -> dict:
        if meta.get('source') == 'autonomy' and str(meta.get('response') or '').strip():
            summary = 'Past autonomy wake — assistant: ' + str(meta['response'])
        else:
            summary = (
                meta.get('query') or meta.get('summary') or
                meta.get('text') or str(meta.get('emotion_primary', ''))
            )
        summary = re.sub(r'\s+', ' ', str(summary)).strip()[:120]
        return {
            'memory_id': str(memory_id),
            'score':     float(score),
            'summary':   summary,
            'emotion':   meta.get('emotion_primary', 'unknown'),
            'via':       via,
        }

    def _graph_neighbours(self, novel_vec: np.ndarray, width: int) -> list[tuple]:
        """The dream's neighbours in the HNSW graph. Graph search only: when
        the index is absent or the query fails this raises; it never scans."""
        store = self.store
        vector = np.asarray(novel_vec, dtype=np.float32)
        if vector.ndim != 1 or vector.shape[0] != store.dim:
            raise RuntimeError(
                f'[InsightVerbalizer] dream vector has shape {vector.shape}, expected ({store.dim},)')
        with store._lock:
            index = store.index
            if index is None:
                raise RuntimeError(
                    '[InsightVerbalizer] HNSW index is unavailable; refusing to fall back to a scan.')
            count = len(store._label_to_id)
            if count == 0:
                return []
            k = min(int(width), count)
            previous_ef = int(index.ef)
            # hnswlib cannot return k neighbours with a search depth below k.
            index.set_ef(max(previous_ef, k + 16))
            try:
                return store.search(vector, top_k=k)
            finally:
                index.set_ef(previous_ef)

    def _nearest_real_memories(self, novel_vec: np.ndarray, top_k: int = 3,
                               seed_scores: Optional[dict] = None) -> list[dict]:
        """
        The first-class memories this dream leads back to.

        Seeds: the memories the dream was formed from (below.latest_scores).
        Echoes: the dream's neighbours in the HNSW graph are mostly other
        dreams; each is followed to the memory it descends from, so the dreams
        act as the bridge to older memories instead of being discarded. The
        search widens until enough distinct memories appear. below_loop_novel
        and rsi_insight records are never quoted themselves.
        """
        if self.store.db is None:
            raise RuntimeError('[InsightVerbalizer] store.init() must be called first.')
        cache: dict = {}

        seeds: list[dict] = []
        seed_ids: set[str] = set()
        for raw_id, score in (seed_scores or {}).items():
            resolved = self._top_level_memory(self._seed_id(raw_id), cache)
            if resolved is None:
                continue
            memory_id, meta = resolved
            if memory_id in seed_ids:
                continue
            seed_ids.add(memory_id)
            if self._quotable(meta):
                seeds.append(self._prompt_entry(memory_id, meta, float(score), 'seed'))
        seeds.sort(key=lambda entry: entry['score'], reverse=True)

        # Keep room for at least one echo whenever the prompt has more than one slot.
        seed_slots = min(len(seeds), max(top_k - 1, 0))
        echoes_needed = top_k - seed_slots

        echoes: dict[str, dict] = {}
        for width in self.LINEAGE_WIDTHS:
            neighbours = self._graph_neighbours(novel_vec, width)
            echoes = {}
            for memory_id, score, metadata in neighbours:
                meta = dict(metadata or {})
                origin = meta.get('parent_id')
                resolved = self._top_level_memory(origin if origin is not None else memory_id, cache)
                if resolved is None:
                    continue
                parent_id, parent_meta = resolved
                if parent_id in seed_ids or not self._quotable(parent_meta):
                    continue
                slot = echoes.setdefault(parent_id, {'meta': parent_meta, 'mass': 0.0, 'best': float('-inf')})
                slot['mass'] += max(0.0, float(score))
                slot['best'] = max(slot['best'], float(score))
            if len(echoes) >= echoes_needed or len(neighbours) < width:
                break

        ranked = sorted(echoes.items(), key=lambda item: (item[1]['mass'], item[1]['best']), reverse=True)
        echo_entries = [self._prompt_entry(parent_id, slot['meta'], slot['best'], 'echo')
                        for parent_id, slot in ranked]

        output = seeds[:seed_slots] + echo_entries[:echoes_needed]
        if len(output) < top_k:
            output += seeds[seed_slots:seed_slots + (top_k - len(output))]
        return output

    def _build_prompt(self, memories: list[dict], dream_counter: int) -> str:
        lines = [
            f"[Internal reflection — dream cycle {dream_counter}]",
            "",
            "During background processing, these memory clusters converged:",
        ]
        for i, mem in enumerate(memories, 1):
            lines.append(
                f"  {i}. \"{mem['summary']}\""
                f" (emotion: {mem['emotion']}, resonance: {mem['score']:.2f})"
            )
        lines += [
            "",
            "What connection or insight does this suggest? "
            "Respond in 2-3 sentences as a genuine internal reflection. "
            "Be specific about the pattern — not generic. "
            "This will be stored as a new memory.",
        ]
        return "\n".join(lines)

    def _loop(self):
        # stagger — give below loop time to build a few cycles first
        self._stop_event.wait(min(INSIGHT_INTERVAL * 0.5, 90.0))
        while self._running:
            try:
                self._tick()
            except Exception:
                # never crash the thread, and never fail silently
                logger.exception('[InsightVerbalizer] reflection cycle failed')
            self._stop_event.wait(INSIGHT_INTERVAL)

    def _tick(self):
        dream_counter, novel_vec, seed_scores = self._dream_snapshot()

        # guards
        if novel_vec is None:
            logger.info('[InsightVerbalizer] skipped: the below loop has not produced a dream yet')
            return
        if dream_counter == self._last_dream_id:
            logger.info('[InsightVerbalizer] skipped: dream %s was already verbalized', dream_counter)
            return   # same dream as last time
        memory_count = self._memory_count()
        if memory_count < self.MIN_MEMORIES:
            logger.info('[InsightVerbalizer] skipped: %d memories stored, %d needed',
                        memory_count, self.MIN_MEMORIES)
            return

        memories = self._nearest_real_memories(novel_vec, top_k=3, seed_scores=seed_scores)
        if len(memories) < self.MIN_PROMPT_MEMORIES:
            logger.warning('[InsightVerbalizer] dream %s not verbalized: only %d source memories '
                           'could be traced from it (%d needed)',
                           dream_counter, len(memories), self.MIN_PROMPT_MEMORIES)
            return

        prompt  = self._build_prompt(memories, dream_counter)
        context = np.zeros(self.swarm.dim, dtype=np.float32)
        response = self.adapter.complete(prompt, context)

        if self.adapter._failed(response) or not response.strip():
            # no live backend right now — skip, try next cycle
            detail = re.sub(r'\s+', ' ', str(response)).strip()[:300] or 'empty reply'
            if isinstance(self.adapter, MemoryOnlyAdapter):
                logger.info('[InsightVerbalizer] dream %s not verbalized: no model is attached', dream_counter)
            else:
                logger.warning('[InsightVerbalizer] dream %s not verbalized: the model gave no usable '
                               'reply (%s)', dream_counter, detail)
            return

        # embed and store the insight
        tagger      = EmotionalTagger()
        insight_meta = tagger.tag(response)
        combined    = f"[RSI Insight — dream {dream_counter}]\n{response}"
        insight_vec = self.swarm.embed(combined)

        payload = asdict(insight_meta)
        payload.update({
            'text':            combined,
            'query':           prompt[:300],
            'response':        response,
            'summary':         f"rsi_insight: {response[:160]}",
            'memory_kind':     'rsi_insight',
            'source':          'insight_verbalizer',
            'dream_counter':   dream_counter,
            'seed_memory_ids': [m['memory_id'] for m in memories],
        })
        insight_id = self.store.store(insight_vec, payload)
        # Marked only once the insight is saved: if the embed or the save
        # fails, this dream stays eligible instead of being skipped.
        self._last_dream_id = dream_counter

        # boost seed memories + the new insight — compounding
        if self.rsi is not None:
            seed_ids = [m['memory_id'] for m in memories]
            self.rsi.boost(seed_ids + [insight_id])

        # push to queue for frontend
        self.insight_queue.appendleft({
            'timestamp':     time.time(),
            'dream_counter': dream_counter,
            'insight':       response,
            'seeds':         [m['summary'] for m in memories],
            'memory_id':     insight_id,
        })
        logger.info('[InsightVerbalizer] dream %s verbalized: insight %s from %s',
                    dream_counter, insight_id,
                    ', '.join(f"{m['memory_id']} ({m.get('via', 'memory')})" for m in memories))


# ─────────────────────────────────────────────
# SECTION 13 — MODEL ADAPTERS
# Thin wrappers: same interface regardless of API or local model.
# ─────────────────────────────────────────────

class BaseAdapter:
    """Common interface. All adapters implement .complete(prompt, context) → str."""
    def __init__(self, model: Optional[str] = None, base_url: Optional[str] = None, api_key: Optional[str] = None):
        self.model = model
        self.base_url = base_url
        self.api_key = api_key

    def _context_block(self, context: np.ndarray) -> str:
        vec = np.asarray(context, dtype=np.float32).flatten()
        if vec.size == 0:
            return 'No synthesized context available.'
        preview = ', '.join(f'{value:.4f}' for value in vec[:12])
        return f"context_dim={vec.size}; context_preview=[{preview}]"

    def _http_request(self, method: str, url: str, payload: Optional[dict] = None, headers: Optional[dict[str, str]] = None) -> bytes:
        body = orjson.dumps(payload) if payload is not None else None
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                **({'Content-Type': 'application/json'} if payload is not None else {}),
                **(headers or {}),
            },
            method=method,
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.read()

    def _http_json(self, url: str, payload: dict, headers: Optional[dict[str, str]] = None) -> dict:
        return orjson.loads(self._http_request('POST', url, payload=payload, headers=headers))

    def _http_get_json(self, url: str, headers: Optional[dict[str, str]] = None) -> dict:
        return orjson.loads(self._http_request('GET', url, headers=headers))

    def _append_query(self, url: str, **params: str) -> str:
        if not params:
            return url
        parsed = urllib.parse.urlsplit(url)
        query = dict(urllib.parse.parse_qsl(parsed.query, keep_blank_values=True))
        for key, value in params.items():
            if value:
                query[key] = value
        return urllib.parse.urlunsplit((
            parsed.scheme,
            parsed.netloc,
            parsed.path,
            urllib.parse.urlencode(query),
            parsed.fragment,
        ))

    def _is_local_base(self) -> bool:
        if not self.base_url:
            return False
        host = urllib.parse.urlsplit(self.base_url).hostname or ''
        return host in {'127.0.0.1', 'localhost', '::1'}

    def _local_port_open(self) -> bool:
        if not self.base_url:
            return False
        parsed = urllib.parse.urlsplit(self.base_url)
        host = parsed.hostname or ''
        if host not in {'127.0.0.1', 'localhost', '::1'}:
            return True
        port = parsed.port
        if port is None:
            port = 443 if parsed.scheme == 'https' else 80
        try:
            with socket.create_connection((host, port), timeout=0.35):
                return True
        except Exception:
            return False

    def _missing(self, backend: str) -> str:
        return (
            f'[{backend}] Adapter unavailable. Configure model/base URL/API key for this backend, '
            f'or switch to another adapter such as openai-compatible or local ollama.'
        )

    def _failed(self, response: str) -> bool:
        return (
            not response.strip()
            or response.startswith('[memory]')
            or response.startswith('[callable]')
            or response.startswith('[anthropic]')
            or response.startswith('[openai]')
            or response.startswith('[openai_compat]')
            or response.startswith('[gemini]')
            or response.startswith('[xai]')
            or response.startswith('[deepseek]')
            or response.startswith('[qwen]')
            or response.startswith('[llamacpp]')
            or response.startswith('[ollama]')
            or response.startswith('[auto]')
        )

    def _flatten_text(self, content: Any) -> str:
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                    continue
                if not isinstance(item, dict):
                    continue
                if isinstance(item.get('text'), str):
                    parts.append(item['text'])
                    continue
                if isinstance(item.get('content'), str):
                    parts.append(item['content'])
            return '\n'.join(part.strip() for part in parts if part and part.strip()).strip()
        if isinstance(content, dict):
            for key in ('text', 'content'):
                if isinstance(content.get(key), str):
                    return content[key].strip()
        return ''

    def _extract_openai_text(self, data: dict) -> str:
        output_text = data.get('output_text')
        if isinstance(output_text, str) and output_text.strip():
            return output_text.strip()

        output = data.get('output') or []
        parts: list[str] = []
        for item in output:
            if not isinstance(item, dict):
                continue
            content = item.get('content') or []
            text = self._flatten_text(content)
            if text:
                parts.append(text)
        if parts:
            return '\n'.join(parts).strip()

        choices = data.get('choices') or []
        if choices:
            message = choices[0].get('message') or {}
            text = self._flatten_text(message.get('content'))
            if text:
                return text
        return ''

    def _choose_model(self, discovered: list[str], preferred: list[str]) -> Optional[str]:
        if self.model and (not discovered or self.model in discovered):
            return self.model
        for candidate in preferred:
            if candidate in discovered:
                return candidate
        if discovered:
            return discovered[0]
        return self.model

    def list_models(self) -> list[str]:
        return []

    def complete(self, prompt: str, context: np.ndarray) -> str:
        raise NotImplementedError


class MemoryOnlyAdapter(BaseAdapter):
    """Default memory-only mode. Luxdona stores and retrieves without contacting any backend."""
    def __init__(self):
        super().__init__(model='memory-only')

    def complete(self, prompt: str, context: np.ndarray) -> str:
        return '[memory] no host completion adapter configured'


class CallableAdapter(BaseAdapter):
    """Host-supplied completion callable for embedding Luxdona into another app."""
    def __init__(self, fn: Any):
        super().__init__(model='host-callable')
        self.fn = fn

    def complete(self, prompt: str, context: np.ndarray) -> str:
        try:
            result = self.fn(prompt, context)
        except Exception as exc:
            # Full traceback to the log file; the caller reports the failure.
            logger.warning('[callable] host completion raised', exc_info=True, extra={'tui': False})
            return f'[callable] host completion failed: {exc}'
        if result is None:
            return '[callable] host completion returned no content'
        return str(result).strip()


class AnthropicAdapter(BaseAdapter):
    """Claude via Anthropic API. context injected as system message."""
    def __init__(self):
        super().__init__(
            model=os.environ.get('ANTHROPIC_MODEL', 'claude-haiku-4-5-20251001'),
            base_url=os.environ.get('ANTHROPIC_BASE_URL', 'https://api.anthropic.com'),
            api_key=os.environ.get('ANTHROPIC_API_KEY'),
        )
        self._preferred_models = [
            # Claude 4.6 — current generation (Feb 2026)
            'claude-sonnet-4-6',              # current default; best balance speed+quality
            'claude-sonnet-4-6-20260218',     # pinned versioned ID
            'claude-opus-4-6',                # most capable
            # Claude 4.5 — previous stable generation (Oct–Nov 2025)
            'claude-opus-4-5',
            'claude-opus-4-5-20251101',
            'claude-sonnet-4-5',
            'claude-sonnet-4-5-20250929',
            'claude-haiku-4-5',               # fast/cheap; 200K ctx
            'claude-haiku-4-5-20251001',
        ]

    def list_models(self) -> list[str]:
        if not self.api_key:
            return []
        try:
            data = self._http_get_json(
                f"{self.base_url.rstrip('/')}/v1/models",
                headers={
                    'x-api-key': self.api_key,
                    'anthropic-version': '2023-06-01',
                },
            )
        except Exception:
            return []
        rows = data.get('data') or []
        models: list[str] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            model_id = row.get('id')
            if isinstance(model_id, str) and model_id:
                models.append(model_id)
        return models

    def complete(self, prompt: str, context: np.ndarray) -> str:
        if not self.api_key:
            return self._missing('anthropic')
        discovered = self.list_models()
        model = self._choose_model(discovered, self._preferred_models) or self.model
        payload = {
            'model': model,
            'max_tokens': int(os.environ.get('ANTHROPIC_MAX_TOKENS', '700')),
            'system': self._context_block(context),
            'messages': [{'role': 'user', 'content': prompt}],
        }
        try:
            data = self._http_json(
                f"{self.base_url.rstrip('/')}/v1/messages",
                payload,
                headers={
                    'x-api-key': self.api_key,
                    'anthropic-version': '2023-06-01',
                },
            )
        except Exception as e:
            return f"[anthropic] request failed: {e}"
        content = data.get('content') or []
        texts = [block.get('text', '') for block in content if isinstance(block, dict)]
        return '\n'.join(part for part in texts if part).strip() or '[anthropic] empty response'


class OpenAICompatibleAdapter(BaseAdapter):
    """Generic OpenAI-compatible adapter for hosted or local backends."""
    def __init__(
        self,
        provider_name: str,
        model_env: str,
        default_model: str,
        base_env: str,
        default_base: str,
        key_env: Optional[str] = None,
        key_required: bool = True,
        preferred_models: Optional[list[str]] = None,
    ):
        super().__init__(
            model=os.environ.get(model_env, default_model),
            base_url=os.environ.get(base_env, default_base),
            api_key=os.environ.get(key_env) if key_env else None,
        )
        self.provider_name = provider_name
        self.key_required = key_required
        self._preferred_models = preferred_models or []
        self._key_env = key_env

    def _auth_headers(self) -> dict[str, str]:
        if self.api_key:
            return {'Authorization': f'Bearer {self.api_key}'}
        return {}

    def list_models(self) -> list[str]:
        if self._is_local_base() and not self._local_port_open():
            return []
        try:
            data = self._http_get_json(
                f"{self.base_url.rstrip('/')}/models",
                headers=self._auth_headers(),
            )
        except Exception:
            return []
        rows = data.get('data') or []
        models: list[str] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            model_id = row.get('id')
            if isinstance(model_id, str) and model_id:
                models.append(model_id)
        return models

    def complete(self, prompt: str, context: np.ndarray) -> str:
        headers = self._auth_headers()
        if self.key_required and not self.api_key:
            return self._missing(self.provider_name)
        if self._is_local_base() and not self._local_port_open():
            return self._missing(self.provider_name)
        discovered = self.list_models()
        model = self._choose_model(discovered, self._preferred_models) or self.model

        payload = {
            'model': model,
            'messages': [
                {'role': 'system', 'content': self._context_block(context)},
                {'role': 'user', 'content': prompt},
            ],
            'temperature': float(os.environ.get(f'{self.provider_name.upper()}_TEMPERATURE', os.environ.get('OPENAI_TEMPERATURE', '0.3'))),
        }
        try:
            data = self._http_json(f"{self.base_url.rstrip('/')}/chat/completions", payload, headers=headers)
        except Exception as e:
            return f"[{self.provider_name}] request failed: {e}"
        text = self._extract_openai_text(data)
        return text or f'[{self.provider_name}] empty response'


class OpenAIAdapter(OpenAICompatibleAdapter):
    """OpenAI API with Responses-first fallback to chat/completions."""
    def __init__(self):
        super().__init__(
            provider_name='openai',
            model_env='OPENAI_MODEL',
            default_model='gpt-5.4-mini',
            base_env='OPENAI_BASE_URL',
            default_base='https://api.openai.com/v1',
            key_env='OPENAI_API_KEY',
            key_required=True,
            preferred_models=[
                # GPT-5.4 family — current frontier (Mar 2026), 1M ctx, built-in computer use
                'gpt-5.4',          # best intelligence: agentic, coding, professional workflows
                'gpt-5.4-pro',      # gpt-5.4 with more compute for harder problems
                'gpt-5.4-mini',     # strongest mini: coding, computer use, subagents
                'gpt-5.4-nano',     # cheapest gpt-5.4-class, high-volume simple tasks
                # GPT-5 family — previous reasoning gen (configurable reasoning_effort)
                # NOTE: gpt-5 uses reasoning_effort param, not temperature
                'gpt-5-mini',       # near-frontier, cost-sensitive, low-latency, high-volume
                'gpt-5-nano',       # fastest/cheapest gpt-5-class
                'gpt-5',            # previous reasoning flagship; pass reasoning_effort=high/low
                # GPT-5 Codex family — agentic coding specialists (Responses API)
                'gpt-5.3-codex',    # most capable agentic coding model; supports xhigh reasoning
                'gpt-5.2-codex',    # long-horizon agentic coding
                'gpt-5.1-codex-max',# gpt-5.1-codex for long-running project-scale tasks
                'gpt-5.1-codex',    # gpt-5.1 optimized for Codex agentic coding
                'gpt-5.1-codex-mini',# smaller/cheaper gpt-5.1-codex
                'gpt-5-codex',      # gpt-5 optimized for agentic coding in Codex
                # Open-weight — Apache 2.0, self-hostable (verbatim from OpenAI developers page)
                'gpt-oss-120b',     # most powerful open-weight, fits H100
                'gpt-oss-20b',      # medium open-weight, low latency
                # Deep research specialists
                'o3-deep-research',     # most powerful deep research model
                'o4-mini-deep-research',# faster/affordable deep research
                # GPT-4.1 — smartest non-reasoning fallback
                'gpt-4.1',
            ],
        )

    def complete(self, prompt: str, context: np.ndarray) -> str:
        if not self.api_key:
            return self._missing('openai')
        discovered = self.list_models()
        model = self._choose_model(discovered, self._preferred_models) or self.model
        headers = self._auth_headers()
        payload = {
            'model': model,
            'input': [
                {'role': 'system', 'content': [{'type': 'input_text', 'text': self._context_block(context)}]},
                {'role': 'user', 'content': [{'type': 'input_text', 'text': prompt}]},
            ],
            'temperature': float(os.environ.get('OPENAI_TEMPERATURE', '0.3')),
        }
        try:
            data = self._http_json(f"{self.base_url.rstrip('/')}/responses", payload, headers=headers)
            text = self._extract_openai_text(data)
            if text:
                return text
        except Exception:
            pass
        return super().complete(prompt, context)


class GeminiAdapter(BaseAdapter):
    """Google Gemini direct REST adapter."""
    def __init__(self):
        super().__init__(
            model=os.environ.get('GEMINI_MODEL', 'gemini-3-flash-preview'),
            base_url=os.environ.get('GEMINI_BASE_URL', 'https://generativelanguage.googleapis.com/v1beta'),
            api_key=os.environ.get('GEMINI_API_KEY'),
        )
        self._preferred_models = [
            # Gemini 3.x — preview (gemini-3-pro-preview retired 2026-03-09)
            # All Gemini 3.x use thinkingConfig.thinkingLevel (not temperature)
            'gemini-3.1-pro-preview',         # most capable, reasoning-first, 1M ctx, agentic
            'gemini-3-flash-preview',         # Pro-level intelligence at Flash speed, 1M ctx
            'gemini-3.1-flash-lite-preview',  # fastest/cheapest Gemini 3, high-volume tasks
            # Gemini 2.5 — current stable production generation
            'gemini-2.5-pro',                 # most powerful stable, adaptive thinking, 1M ctx
            'gemini-2.5-flash',               # fast + capable, controllable thinking budgets
            'gemini-2.5-flash-lite',          # ultra-efficient high-throughput
        ]

    def list_models(self) -> list[str]:
        if not self.api_key:
            return []
        try:
            data = self._http_get_json(
                self._append_query(f"{self.base_url.rstrip('/')}/models", key=self.api_key)
            )
        except Exception:
            return []
        rows = data.get('models') or []
        models: list[str] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            for key in ('name', 'baseModelId', 'displayName'):
                value = row.get(key)
                if isinstance(value, str) and value:
                    value = value.removeprefix('models/')
                    if value not in models:
                        models.append(value)
                    break
        return models

    def complete(self, prompt: str, context: np.ndarray) -> str:
        if not self.api_key:
            return self._missing('gemini')
        discovered = self.list_models()
        model = self._choose_model(discovered, self._preferred_models) or self.model
        # Gemini 3.x uses thinkingConfig.thinkingLevel (LOW/MEDIUM/HIGH) in generationConfig.
        # Temperature is not recommended for Gemini 3 — use the model default of 1.0.
        # Gemini 2.x uses temperature as before.
        if model.startswith('gemini-3'):
            thinking_level = os.environ.get('GEMINI_THINKING_LEVEL', 'MEDIUM')
            gen_config: dict = {'thinkingConfig': {'thinkingLevel': thinking_level}}
        else:
            gen_config = {'temperature': float(os.environ.get('GEMINI_TEMPERATURE', '0.3'))}
        payload = {
            'contents': [
                {
                    'role': 'user',
                    'parts': [
                        {'text': f"{self._context_block(context)}\n\nUser prompt:\n{prompt}"},
                    ],
                },
            ],
            'generationConfig': gen_config,
        }
        try:
            data = self._http_json(
                self._append_query(
                    f"{self.base_url.rstrip('/')}/models/{model}:generateContent",
                    key=self.api_key,
                ),
                payload,
            )
        except Exception as e:
            return f"[gemini] request failed: {e}"
        candidates = data.get('candidates') or []
        if not candidates:
            return '[gemini] empty response'
        content = candidates[0].get('content') or {}
        parts = content.get('parts') or []
        texts = [part.get('text', '') for part in parts if isinstance(part, dict)]
        return '\n'.join(part for part in texts if part).strip() or '[gemini] empty response'


class XAIAdapter(OpenAICompatibleAdapter):
    """xAI Grok via official API."""
    def __init__(self):
        super().__init__(
            provider_name='xai',
            model_env='XAI_MODEL',
            default_model='grok-4.1',
            base_env='XAI_BASE_URL',
            default_base='https://api.x.ai/v1',
            key_env='XAI_API_KEY',
            key_required=True,
            preferred_models=[
                # Grok 4.1 — next gen flagship (dot naming)
                'grok-4.1',                         # next gen flagship
                'grok-4.1-mini',                    # lightweight 4.1
                # Grok 4 — previous stable
                'grok-4',                           # base flagship
                'grok-4-07-09',                     # versioned snapshot
                'grok-4-fast-reasoning',            # fast with CoT
                'grok-4-fast-non-reasoning',        # fast, no CoT
                # Grok 4-1 Fast — dash-not-dot series
                'grok-4-1-fast-reasoning',          # agentic tasks, with CoT
                'grok-4-1-fast-non-reasoning',      # general chat, no CoT
                # Grok 4.20 beta — three task-specific variants
                'grok-4.20-beta-0309',              # base beta
                'grok-4.20-beta-0309-reasoning',    # deep reasoning, complex tasks
                'grok-4.20-beta-0309-non-reasoning',# fast general chat, no CoT
                'grok-4.20-multi-agent-beta-0309',  # multi-agent research orchestration
                # Grok Code
                'grok-code-fast-1',                 # coding specialist
            ],
        )


class DeepSeekAdapter(OpenAICompatibleAdapter):
    """DeepSeek via official OpenAI-compatible API."""
    def __init__(self):
        super().__init__(
            provider_name='deepseek',
            model_env='DEEPSEEK_MODEL',
            default_model='deepseek-chat',
            base_env='DEEPSEEK_BASE_URL',
            default_base='https://api.deepseek.com/v1',
            key_env='DEEPSEEK_API_KEY',
            key_required=True,
            preferred_models=['deepseek-chat', 'deepseek-reasoner'],
        )


class QwenAdapter(OpenAICompatibleAdapter):
    """Qwen via DashScope-compatible OpenAI surface."""
    def __init__(self):
        api_key = os.environ.get('QWEN_API_KEY') or os.environ.get('DASHSCOPE_API_KEY')
        super().__init__(
            provider_name='qwen',
            model_env='QWEN_MODEL',
            default_model='qwen-plus',
            base_env='QWEN_BASE_URL',
            default_base='https://dashscope-intl.aliyuncs.com/compatible-mode/v1',
            key_env=None,
            key_required=True,
            preferred_models=[
                'qwen3.5-plus', 'qwen-plus', 'qwen-plus-latest',
                'qwen3.5-flash', 'qwen-flash', 'qwen-flash-latest',
                'qwen3-max', 'qwen-max', 'qwen-max-latest',
                'qwen-turbo', 'qwen-turbo-latest',
                'qwq-plus', 'qwq-plus-latest', 'qwq-32b',
                'qwen3-coder-plus', 'qwen-coder-turbo',
                'qwen3-235b-a22b', 'qwen3-32b', 'qwen3-8b',
            ],
        )
        self.api_key = api_key


class LlamaCppAdapter(OpenAICompatibleAdapter):
    """llama.cpp OpenAI-compatible local server."""
    def __init__(self):
        super().__init__(
            provider_name='llamacpp',
            model_env='LLAMACPP_MODEL',
            default_model='local-model',
            base_env='LLAMACPP_BASE_URL',
            default_base='http://127.0.0.1:8080/v1',
            key_env='LLAMACPP_API_KEY',
            key_required=False,
            preferred_models=[],
        )


class GenericOpenAICompatAdapter(OpenAICompatibleAdapter):
    """Catch-all OpenAI-compatible adapter for vLLM, LM Studio, OpenRouter-style bridges, etc."""
    def __init__(self):
        super().__init__(
            provider_name='openai_compat',
            model_env='OPENAI_COMPAT_MODEL',
            default_model='generic-model',
            base_env='OPENAI_COMPAT_BASE_URL',
            default_base='http://127.0.0.1:8000/v1',
            key_env='OPENAI_COMPAT_API_KEY',
            key_required=False,
            preferred_models=[],
        )


class OllamaAdapter(BaseAdapter):
    """Local Ollama via /api/chat (current endpoint). Works on Termux with no internet needed."""
    def __init__(self):
        super().__init__(
            model=os.environ.get('OLLAMA_MODEL', 'llama3.3'),
            base_url=os.environ.get('OLLAMA_BASE_URL', 'http://127.0.0.1:11434'),
        )

    def list_models(self) -> list[str]:
        if self._is_local_base() and not self._local_port_open():
            return []
        try:
            data = self._http_get_json(f"{self.base_url.rstrip('/')}/api/tags")
        except Exception:
            return []
        models = []
        for row in data.get('models') or []:
            if not isinstance(row, dict):
                continue
            name = row.get('name')
            if isinstance(name, str) and name:
                models.append(name)
        return models

    def complete(self, prompt: str, context: np.ndarray) -> str:
        if self._is_local_base() and not self._local_port_open():
            return self._missing('ollama')
        discovered = self.list_models()
        model = self._choose_model(discovered, [self.model] if self.model else []) or self.model
        payload = {
            'model': model,
            'messages': [
                {'role': 'system', 'content': self._context_block(context)},
                {'role': 'user', 'content': prompt},
            ],
            'stream': False,
            'options': {
                'temperature': float(os.environ.get('OLLAMA_TEMPERATURE', '0.3')),
            },
        }
        try:
            data = self._http_json(f"{self.base_url.rstrip('/')}/api/chat", payload)
        except Exception as e:
            return f"[ollama] request failed: {e}"
        message = data.get('message') or {}
        return (message.get('content') or '').strip() or '[ollama] empty response'


class AutoAdapter(BaseAdapter):
    """
    Choose the best available backend automatically.
    Always tries local (ollama, llamacpp) first — free, no API cost.
    Falls back to `cloud_preferred` provider, then the rest.

    Pass cloud_preferred to pin which paid API is the fallback:
        AutoAdapter(cloud_preferred='xai')      # grok
        AutoAdapter(cloud_preferred='gemini')   # gemini agent
        AutoAdapter(cloud_preferred='anthropic')# claude agent
    """
    def __init__(self, cloud_preferred: Optional[str] = None):
        super().__init__(model='auto')
        self._adapters = {
            'ollama': OllamaAdapter(),
            'llamacpp': LlamaCppAdapter(),
            'openai_compat': GenericOpenAICompatAdapter(),
            'gemini': GeminiAdapter(),
            'xai': XAIAdapter(),
            'deepseek': DeepSeekAdapter(),
            'qwen': QwenAdapter(),
            'openai': OpenAIAdapter(),
            'anthropic': AnthropicAdapter(),
        }
        self._cloud_preferred: Optional[str] = cloud_preferred
        self._preferred: Optional[str] = None

    def complete(self, prompt: str, context: np.ndarray) -> str:
        # cloud_preferred first — avoids loading local models into RAM/VRAM
        # local (llamacpp → ollama) only if cloud fails entirely
        cloud = ['gemini', 'xai', 'deepseek', 'qwen', 'openai', 'anthropic']
        if self._cloud_preferred and self._cloud_preferred in cloud:
            cloud = [self._cloud_preferred] + [n for n in cloud if n != self._cloud_preferred]
        local = ['openai_compat', 'llamacpp', 'ollama']
        order = cloud + local
        if self._preferred in order:
            order = [self._preferred] + [name for name in order if name != self._preferred]

        last_failure = '[auto] no adapter succeeded'
        for name in order:
            adapter = self._adapters[name]
            result = adapter.complete(prompt, context)
            if not adapter._failed(result):
                self._preferred = name
                return result
            last_failure = result
        return last_failure


ADAPTERS = {
    'memory':    MemoryOnlyAdapter,
    'auto':      AutoAdapter,
    'anthropic': AnthropicAdapter,
    'gemini':    GeminiAdapter,
    'xai':       XAIAdapter,
    'deepseek':  DeepSeekAdapter,
    'qwen':      QwenAdapter,
    'llamacpp':  LlamaCppAdapter,
    'openai':    OpenAIAdapter,
    'openai_compat': GenericOpenAICompatAdapter,
    'ollama':    OllamaAdapter,
}


# ─────────────────────────────────────────────
# SECTION 14 — SYSTEM ORCHESTRATOR
# Wires everything together. The one object to rule them all.
# ─────────────────────────────────────────────

class Luxdona:
    """
    Full data flow per memory interaction:
      input → tagger → swarm.embed → above_loop.run
            → recoherence.run (cross-correlates with below)
            → optional host completion adapter
            → store new memory + sub-vectors
            → rsi.log outcome
            → below_loop + file entropy running continuously in background

    Call .start() once. Then use .remember(), .recall(), .get_memory().
    .query() remains as a compatibility alias for conversational hosts.
    """

    def __init__(self, adapter_name: str = DEFAULT_ADAPTER, adapter: Optional[BaseAdapter] = None, completion_fn: Optional[Any] = None, *, embedder=None):
        self.swarm       = EmbedderSwarm(embedder)
        self.store:      Optional[MemoryStore]       = None
        self.sub_vecs:   Optional[SubVectorManager]  = None
        self.tagger      = EmotionalTagger()
        self.entanglement: Optional[EntanglementEngine] = None
        self.tunneling:  Optional[TunnelingRetriever]   = None
        self.above:      Optional[AboveLoop]            = None
        self.cells:      list[MambaCell]                = []
        self.below:      Optional[BelowLoop]            = None
        self.recoherence: Optional[Recoherence]         = None
        self.entropy:    Optional[FileEntropy]          = None
        self.rsi:        Optional[RSILogger]            = None
        self.verbalizer: Optional[InsightVerbalizer]    = None
        if adapter is not None:
            self.adapter = adapter
        elif completion_fn is not None:
            self.adapter = CallableAdapter(completion_fn)
        else:
            self.adapter = ADAPTERS[adapter_name]()
        self._started = False
        self._last_retrieved_ids: list[float] = []
        self._last_context: Optional[np.ndarray] = None
        # The online reranker is initialized during start().
        self.nuance_learner = None

    def _ensure_started(self) -> None:
        if not self._started:
            self.start()

    def _synthesize_context(self, query_text: str, above_results: list[tuple]) -> np.ndarray:
        base = self.swarm.embed(query_text)
        if not above_results:
            return base

        acc = np.array(base, dtype=np.float32)
        total = 1.0
        for memory_id, score, _metadata in above_results[:TOP_K]:
            vector = self.store.load_vector(memory_id) if self.store else None
            if vector is None:
                continue
            weight = max(0.05, float(score))
            acc += weight * vector
            total += weight
        acc /= total
        norm = float(np.linalg.norm(acc))
        if norm > 1e-10:
            acc /= norm
        return acc.astype(np.float32)

    def _format_memory_snippet(self, memory_id: float, score: float, meta: dict) -> str:
        summary = (
            meta.get('query')
            or meta.get('summary')
            or meta.get('text')
            or meta.get('response')
            or str(meta.get('emotion_primary', 'memory'))
        )
        summary = re.sub(r'\s+', ' ', str(summary)).strip()
        return f"room {memory_id}: {summary[:140]} (score={score:.3f})"

    def _topic_keywords(self, prompt: str) -> list[str]:
        words = re.findall(r"[a-zA-Z]{4,}", prompt.lower())
        stop = {
            'what', 'that', 'this', 'with', 'from', 'have', 'your', 'into', 'should',
            'would', 'there', 'about', 'after', 'before', 'when', 'where', 'which',
            'then', 'them', 'they', 'keep', 'even', 'because', 'across', 'still',
        }
        seen = []
        for word in words:
            if word in stop or word in seen:
                continue
            seen.append(word)
        return seen[:6]

    def _match_memory_points(self, prompt: str, above_results: list[tuple]) -> list[str]:
        keywords = self._topic_keywords(prompt)
        points = []
        for memory_id, score, meta in above_results[:6]:
            snippet = self._format_memory_snippet(memory_id, score, meta)
            blob = (meta.get('summary') or meta.get('query') or meta.get('text') or '').lower()
            if not keywords or any(key in blob for key in keywords):
                points.append(snippet)
        if not points:
            points = [self._format_memory_snippet(memory_id, score, meta) for memory_id, score, meta in above_results[:3]]
        return points[:3]

    def _derive_principles(self, prompt: str, above_results: list[tuple]) -> list[str]:
        keywords = self._topic_keywords(prompt)
        fragments = []
        for _memory_id, _score, meta in above_results[:8]:
            text = ' '.join(
                str(meta.get(key, ''))
                for key in ('query', 'summary', 'text', 'response')
            ).lower()
            for key in keywords:
                if key in text:
                    fragments.append(key)
        if not fragments:
            fragments = keywords[:]

        counts: dict[str, int] = {}
        for frag in fragments:
            counts[frag] = counts.get(frag, 0) + 1

        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        principles = []
        for word, _count in ranked[:3]:
            if word == 'continuity':
                principles.append('continuity should persist across resets and sessions')
            elif word == 'graceful':
                principles.append('the system should degrade gracefully when web or backends fail')
            elif word == 'degradation':
                principles.append('failure modes should preserve function rather than halt the system')
            elif word == 'individuality':
                principles.append('time, entropy, and integrated information matter for individuality')
            elif word == 'hilbert':
                principles.append('Hilbert remapping should trigger in practice, not just exist in theory')
            else:
                principles.append(f'{word} remains an active continuity thread')
        return principles

    def _fallback_complete(self, prompt: str, metadata: MemoryMetadata, above_results: list[tuple]) -> str:
        lower = prompt.lower()
        lines = [f"Local synthesis active. Primary emotion: {metadata.emotion_primary}."]

        matched_points = self._match_memory_points(prompt, above_results)
        principles = self._derive_principles(prompt, above_results)
        if any(token in lower for token in ['what do you know', 'summarize', 'what principle', 'what memory', 'after restart']):
            if principles:
                lines.append("Current inferred principles:")
                for item in principles:
                    lines.append(f"- {item}")
            if matched_points:
                lines.append("Best current answer from memory:")
                for point in matched_points:
                    lines.append(f"- {point}")
            else:
                lines.append("No strong prior memory matched this yet.")
        elif any(token in lower for token in ['remember', 'store', 'hold onto', 'keep']):
            lines.append("Stored for continuity.")
            if principles:
                lines.append("Likely governing principle:")
                lines.append(f"- {principles[0]}")
            if matched_points:
                lines.append("Nearest existing anchors:")
                for point in matched_points[:2]:
                    lines.append(f"- {point}")
        else:
            if matched_points:
                lines.append("Closest relevant memories:")
                for point in matched_points:
                    lines.append(f"- {point}")
            else:
                lines.append("No prior memories crossed the retrieval threshold yet.")

        if self.below is not None and self.below.latest_summary:
            lines.append(f"Below loop state: {self.below.latest_summary[:160]}")
        lines.append("Response mode: local fallback because no live backend completed the request.")
        return "\n".join(lines)

    def start(self, before_background_start=None):
        """
        Bring the single-file system into a usable state with sane defaults.
        This is the current no-fuss bootstrap path: local embedders/fallbacks,
        persistent store, above-loop retrieval, universal adapter surface.
        """
        if self._started:
            return self

        self.swarm.load()
        from spiking_eprop import SpikingMemoryNetwork
        from luxdona_bridge import NuanceLearner
        checkpoint = os.path.join(DATA_DIR, 'spiking-network.npz')
        network = SpikingMemoryNetwork.load(checkpoint) if os.path.exists(checkpoint) else SpikingMemoryNetwork()
        self.nuance_learner = NuanceLearner(network)
        self.store = MemoryStore(self.swarm.dim)
        self.store.init()
        self.sub_vecs = SubVectorManager(self.store)
        self.entanglement = EntanglementEngine(self.store)
        self.tunneling = TunnelingRetriever(self.store, self.swarm)
        self.above = AboveLoop(self.store, self.swarm, self.entanglement, self.tunneling)
        os.environ['LUXDONA_EMBED_DIM'] = str(self.swarm.dim)
        cell_dir = os.path.join(DATA_DIR, 'mamba_cells')
        self.cells = [
            MambaCell(role, os.path.join(cell_dir, f'{role.lower()}.json')).load()
            for role in ['E1', 'E2', 'R1', 'R2', 'R3', 'R4']
        ]
        self.below = BelowLoop(self.cells, self.store, self.swarm)
        self.recoherence = Recoherence(self.below, self.cells[-1], self.tagger)
        self.entropy = FileEntropy(self.below, self.swarm)
        self.entropy.learn_document = lambda text, vector: self.nuance_learner.learn_document(
            self, text, vector, os.path.join(DATA_DIR, 'spiking-network.npz'))
        self.rsi = RSILogger(self.store)
        self.verbalizer = InsightVerbalizer(self.below, self.store, self.swarm, self.rsi, self.adapter)
        if before_background_start is not None:
            before_background_start(self)
        self._started = True
        self.below.start()
        self.entropy.start()
        self.verbalizer.start()
        return self

    def stop(self):
        if self.below is not None:
            try:
                self.below.stop()
            except Exception:
                pass
        if self.entropy is not None:
            try:
                self.entropy.stop()
            except Exception:
                pass
        if self.verbalizer is not None:
            try:
                self.verbalizer.stop()
            except Exception:
                pass
        if self.store is not None:
            self.store.close()
        if self.nuance_learner is not None:
            self.nuance_learner.save(os.path.join(DATA_DIR, 'spiking-network.npz'))
        self._started = False

    def remember(
        self,
        text: str,
        response: str = '',
        metadata: Optional[MemoryMetadata] = None,
        *,
        source: str = 'luxdona',
        memory_kind: str = 'memory',
    ) -> float:
        self._ensure_started()
        if not text.strip():
            raise ValueError('[Luxdona] remember() requires non-empty text.')
        active_metadata = metadata if metadata is not None else self.tagger.tag(text)
        stored_id = self._store_new_memory(text, response, active_metadata, source=source, memory_kind=memory_kind)
        if self.rsi is not None:
            self.rsi.log(
                description=text[:600],
                outcome=(response or text)[:600],
                success=True,
                score=0.75,
                memory_ids=[stored_id],
            )
        _bridge_log("memory.remember", text[:500], {"response": (response or "")[:300], "memory_id": stored_id})
        return stored_id

    def recall(self, text: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
        self._ensure_started()
        if not text.strip():
            return []
        if self.nuance_learner is not None:
            output = self.nuance_learner.rank(self, text, top_k=top_k, learn=True)
            self.nuance_learner.save(os.path.join(DATA_DIR, 'spiking-network.npz'))
            self._last_retrieved_ids = [str(item['memory_id']) for item in output]
            return output
        results = self.above.run(text) if self.above is not None else []
        self._last_retrieved_ids = [str(memory_id) for memory_id, _score, _meta in results[:top_k]]
        output: list[dict[str, Any]] = []
        for memory_id, score, metadata in results[:top_k]:
            record = dict(metadata or {})
            record['memory_id'] = memory_id
            record['score'] = float(score)
            output.append(record)
        return output

    def get_memory(self, memory_id: float) -> dict[str, Any]:
        self._ensure_started()
        if self.store is None:
            raise RuntimeError('[Luxdona] start() must be called before get_memory().')
        return self.store.get(memory_id)

    def query(self, text: str) -> str:
        """
        Compatibility surface for hosts that want Luxdona to behave like a
        memory-backed conversational substrate. The memory-native APIs are
        remember(), recall(), and get_memory().
        """
        self._ensure_started()
        if not text.strip():
            return ''

        metadata = self.tagger.tag(text)
        above_results = self.above.run(text) if self.above is not None else []
        self._last_retrieved_ids = [str(memory_id) for memory_id, _score, _meta in above_results]
        query_emotion = metadata.emotion_primary
        if self.recoherence is not None:
            context = self.recoherence.run(above_results, query_emotion)
            if not isinstance(context, np.ndarray) or context.size == 0:
                context = self._synthesize_context(text, above_results)
        else:
            context = self._synthesize_context(text, above_results)
        self._last_context = context

        response = self.adapter.complete(text, context)
        adapter_failed = self.adapter._failed(response)
        if adapter_failed:
            response = self._fallback_complete(text, metadata, above_results)

        stored_memory_id = self._store_new_memory(text, response, metadata, source='luxdona', memory_kind='conversation_turn')
        if self.rsi is not None:
            success = not adapter_failed or bool(above_results)
            task_score = 0.75 if success else 0.35
            related_ids = list(dict.fromkeys(self._last_retrieved_ids + [stored_memory_id]))
            self.rsi.log(
                description=text,
                outcome=response[:600],
                success=success,
                score=task_score,
                memory_ids=related_ids,
            )
        _bridge_log("memory.query", text[:500], {"response": response[:300]})
        return response

    def _store_new_memory(
        self,
        text: str,
        response: str,
        metadata: MemoryMetadata,
        *,
        source: str = 'luxdona',
        memory_kind: str = 'conversation_turn',
    ):
        if self.store is None or self.sub_vecs is None:
            raise RuntimeError('[Luxdona] start() must be called before storing memories.')

        combined = f"User: {text}\nAI: {response}"
        main_vec = self.swarm.embed(combined)
        payload = asdict(metadata)
        payload.update({
            'text': combined,
            'query': text,
            'response': response,
            'summary': f"User: {text[:120]} | AI: {response[:160]}",
            'memory_kind': memory_kind,
            'source': source,
        })
        memory_id = self.store.store(main_vec, payload)

        sub_prompts = []
        for emotion in metadata.emotion_blend[:4]:
            sub_prompts.append((f"{combined}\nfacet:emotion:{emotion}", 'emotion_facet'))
        sub_prompts.append((f"{combined}\nfacet:time:{metadata.day_of_week}:{metadata.time_of_day:.3f}", 'temporal_facet'))

        fragments = [frag.strip() for frag in re.split(r'[.!?]\s+', text) if frag.strip()]
        for fragment in fragments[:2]:
            sub_prompts.append((f"{fragment}\nresponse:{response[:160]}", 'semantic_microfacet'))

        seen_subvectors = set()
        for prompt_text, role in sub_prompts:
            key = (prompt_text, role)
            if key in seen_subvectors:
                continue
            seen_subvectors.add(key)
            sub_metadata = dict(payload)
            sub_metadata['subvector_role'] = role
            sub_metadata['summary'] = f"{role}: {prompt_text[:140]}"
            sub_vec = self.swarm.embed(prompt_text)
            self.sub_vecs.create(memory_id, sub_vec, sub_metadata)

        if self.entanglement is not None and self._last_retrieved_ids:
            related = list(dict.fromkeys(self._last_retrieved_ids + [memory_id]))
            self.entanglement.update_entanglement(related)
            for prior_id in self._last_retrieved_ids[:4]:
                self.entanglement.form_wormhole_if_needed(prior_id, memory_id)
        return memory_id

    def attach_adapter(
        self,
        adapter_name: Optional[str] = None,
        adapter: Optional[BaseAdapter] = None,
        completion_fn: Optional[Any] = None,
    ) -> BaseAdapter:
        if adapter is not None:
            self.adapter = adapter
        elif completion_fn is not None:
            self.adapter = CallableAdapter(completion_fn)
        else:
            self.adapter = ADAPTERS[adapter_name or DEFAULT_ADAPTER]()
        if self.verbalizer is not None:
            self.verbalizer.adapter = self.adapter
        return self.adapter


_DEFAULT_LUXDONA: Optional[Luxdona] = None


def get_default_luxdona(start: bool = True) -> Luxdona:
    global _DEFAULT_LUXDONA
    if _DEFAULT_LUXDONA is None:
        _DEFAULT_LUXDONA = Luxdona()
    if start:
        _DEFAULT_LUXDONA.start()
    return _DEFAULT_LUXDONA


def start() -> Luxdona:
    return get_default_luxdona(start=True)


def stop() -> None:
    global _DEFAULT_LUXDONA
    if _DEFAULT_LUXDONA is not None:
        _DEFAULT_LUXDONA.stop()


def query(text: str) -> str:
    return get_default_luxdona(start=True).query(text)


def remember(text: str, response: str = '', metadata: Optional[MemoryMetadata] = None, **kwargs: Any) -> float:
    return get_default_luxdona(start=True).remember(text, response=response, metadata=metadata, **kwargs)


def recall(text: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
    return get_default_luxdona(start=True).recall(text, top_k=top_k)


def get_memory(memory_id: float) -> dict[str, Any]:
    return get_default_luxdona(start=True).get_memory(memory_id)


def attach_adapter(
    adapter_name: Optional[str] = None,
    adapter: Optional[BaseAdapter] = None,
    completion_fn: Optional[Any] = None,
) -> BaseAdapter:
    return get_default_luxdona(start=True).attach_adapter(
        adapter_name=adapter_name,
        adapter=adapter,
        completion_fn=completion_fn,
    )


def status() -> dict[str, Any]:
    lux = get_default_luxdona(start=True)
    return {
        'started': lux._started,
        'adapter': lux.adapter.__class__.__name__,
        'memory_only': isinstance(lux.adapter, MemoryOnlyAdapter),
        'supported_adapters': sorted(ADAPTERS.keys()),
        'has_below_loop': lux.below is not None,
        'has_file_entropy': lux.entropy is not None,
        'last_retrieved_ids': list(lux._last_retrieved_ids),
        'context_dim': int(lux._last_context.shape[0]) if isinstance(lux._last_context, np.ndarray) else 0,
    }


def providers() -> list[str]:
    return sorted(ADAPTERS.keys())


def discover_models(provider: Optional[str] = None) -> Any:
    names = [provider] if provider else [name for name in sorted(ADAPTERS.keys()) if name != 'auto']
    discovered: dict[str, list[str]] = {}
    for name in names:
        factory = ADAPTERS.get(name)
        if factory is None:
            continue
        try:
            adapter = factory()
            discovered[name] = adapter.list_models()
        except Exception:
            discovered[name] = []
    if provider is not None:
        return discovered.get(provider, [])
    return discovered


luxdona = get_default_luxdona(start=os.environ.get("LUXDONA_DEFER_START", "1") != "1")


# ─────────────────────────────────────────────
# OPTIONAL CONNECTORS
# luxdona IS the memory layer — other tools connect TO it via their connect().
# It can optionally log its own activity to a connected logger (luxumbravol).
#
#   import luxumbravol
#   luxdona.connect("logger", luxumbravol)   # log every remember / recall
#   luxdona.autoconnect()                    # try all installed siblings at once
# ─────────────────────────────────────────────

_BRIDGES: dict = {}


def connect(name: str, obj) -> None:
    """Register a sibling tool bridge.
    name: "logger"   → luxumbravol — must have .log(role, content, meta=None)
          "calendar" → luxumbrachronos — optional cross-tool linking
          "voice"    → luxvox Luxvox instance or callable(text)
    obj:  the module, instance, or callable to wire in
    """
    _BRIDGES[name] = obj


def autoconnect() -> dict:
    """Try to import and connect every installed sibling tool.
    Returns {"logger": True/False, "calendar": True/False, "voice": True/False}.
    Skips "memory" to avoid self-import loops.
    """
    import importlib as _il
    _result = {}
    for _n, _m in [("logger", "luxumbravol"), ("calendar", "luxumbrachronos"), ("voice", "luxvox")]:
        try:
            _BRIDGES[_n] = _il.import_module(_m)
            _result[_n] = True
        except ImportError:
            _result[_n] = False
    return _result


def _bridge_log(role: str, content: str, metadata: dict = None) -> None:
    """Fire-and-forget log call. No-op if no logger is connected."""
    _lg = _BRIDGES.get("logger")
    if _lg is None:
        return
    try:
        _lg.log(role, content, metadata)
    except Exception:
        pass


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Luxdona')
    parser.add_argument('--adapter', default=DEFAULT_ADAPTER,
                        choices=list(ADAPTERS.keys()))
    args = parser.parse_args()

    system = Luxdona(adapter_name=args.adapter)
    system.start()

    print(f"Luxdona running on {platform.system()}"
          f"{' (Termux)' if IS_TERMUX else ''}. Ctrl+C to exit.")

    try:
        while True:
            user_input = input('\n> ')
            if not user_input.strip():
                continue
            response = system.query(user_input)
            print(response)
    except KeyboardInterrupt:
        system.stop()
        print('\nShutdown clean.')


if __name__ == '__main__':
    main()
