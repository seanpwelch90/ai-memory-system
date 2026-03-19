#!/usr/bin/env python3
"""
Memory System — MemorySystem class
------------------------------------
Provides store(), search(), get_context(), and extract_from_conversation()
for the OpenClaw memory database.

Hybrid retrieval:
  score = (semantic × w_s) + (keyword × w_k) + (temporal × w_t) + (importance × w_i)

Designed to run from the system Python using the memory_env venv for heavy
packages (sentence-transformers, sqlite-vec).  Falls back gracefully when
those packages are absent.

Usage:
    from scripts.memory_system import MemorySystem
    ms = MemorySystem()
    ms.store("Disney trip is March 27 – April 1 at Coronado Springs", importance=0.9, tags=["disney", "travel"])
    results = ms.search("Disney trip dates")
    ctx = ms.get_context("planning Disney", budget=2000)
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import struct
import sys
import uuid
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Optional

# ── Paths ────────────────────────────────────────────────────────────────────
WORKSPACE = Path.home() / ".openclaw" / "workspace"
DB_PATH   = WORKSPACE / "memory" / "memory.db"
VENV_DIR  = WORKSPACE / "memory_env"

EMBEDDING_DIM = 384

# ── Optional heavy imports ────────────────────────────────────────────────────
_embedder   = None   # SentenceTransformer instance (lazy)
_has_vec    = False  # sqlite-vec loaded

def _venv_site() -> Optional[Path]:
    for d in (VENV_DIR / "lib").iterdir() if (VENV_DIR / "lib").exists() else []:
        sp = d / "site-packages"
        if sp.exists():
            return sp
    return None

def _load_venv():
    """Add memory_env/lib/.../site-packages to sys.path so imports work."""
    sp = _venv_site()
    if sp and str(sp) not in sys.path:
        sys.path.insert(0, str(sp))

_load_venv()

def _get_embedder():
    global _embedder
    if _embedder is not None:
        return _embedder
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
        return _embedder
    except Exception:
        return None

def _embed(text: str) -> Optional[bytes]:
    """Return raw float32 bytes (384 dims) or None if unavailable."""
    model = _get_embedder()
    if model is None:
        return None
    vec = model.encode(text, normalize_embeddings=True)
    return struct.pack(f"{EMBEDDING_DIM}f", *vec.tolist())

def _vec_to_list(blob: bytes) -> list[float]:
    return list(struct.unpack(f"{EMBEDDING_DIM}f", blob))

def _cosine(a: bytes, b: bytes) -> float:
    """Cosine similarity between two packed float32 blobs."""
    va = _vec_to_list(a)
    vb = _vec_to_list(b)
    dot = sum(x * y for x, y in zip(va, vb))
    na  = math.sqrt(sum(x * x for x in va)) or 1e-9
    nb  = math.sqrt(sum(x * x for x in vb)) or 1e-9
    return dot / (na * nb)

def _load_vec_ext(conn: sqlite3.Connection) -> bool:
    global _has_vec
    if _has_vec:
        return True

    # Try via import (works when venv site-packages is on sys.path)
    try:
        import sqlite_vec  # type: ignore
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        _has_vec = True
        return True
    except Exception:
        pass

    # Try asking the venv Python for the loadable path
    import subprocess
    venv_py = VENV_DIR / "bin" / "python"
    if venv_py.exists():
        try:
            r = subprocess.run(
                [str(venv_py), "-c",
                 "import sqlite_vec; print(sqlite_vec.loadable_path())"],
                capture_output=True, text=True, timeout=10,
            )
            if r.returncode == 0:
                vec_path = r.stdout.strip()
                conn.enable_load_extension(True)
                try:
                    conn.load_extension(vec_path)
                    _has_vec = True
                    conn.enable_load_extension(False)
                    return True
                except Exception:
                    pass
                conn.enable_load_extension(False)
        except Exception:
            pass

    return False

# ── Domain auto-tagging ─────────────────────────────────────────────────────
# Keyword-based tagging (cheap, explainable). Intended for broad domain buckets.
DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "work": ["job", "career", "meeting", "project", "deadline", "colleague"],
    "family": ["wife", "cassandra", "kid", "child", "parent", "vacation together"],
    "health": ["doctor", "appointment", "medical", "prescription", "lab", "fasting"],
    "finance": ["money", "payment", "subscription", "fsa", "insurance", "geico"],
    "travel": ["flight", "hotel", "trip", "airport", "reynolds calendar"],
    "home": ["house", "repair", "maintenance", "gutter", "fan", "amazon delivery"],
    "govhub": ["ticket", "gh-", "plane", "sprint", "backend", "mobile", "web"],
    "personal": ["hobby", "book", "reading", "podcast"],
}

_DECISION_PHRASES = ["decided", "agreed", "conclusion", "final"]


def detect_domains(text: str) -> list[tuple[str, float]]:
    """Return [(domain, confidence)] based on keyword hits in `text`.

    Confidence heuristic (0-1):
      1 hit  -> 0.50
      2 hits -> 0.75
      3+     -> 1.00

    Special-case: explicit GH- ticket patterns boost govhub.
    """
    lower = text.lower()

    # Special-case common ticket prefix
    if re.search(r"\bgh-\d+\b", lower):
        return [("govhub", 0.95)]

    out: list[tuple[str, float]] = []
    for domain, kws in DOMAIN_KEYWORDS.items():
        hits = 0
        for kw in kws:
            if kw in lower:
                hits += 1
        if hits:
            conf = min(1.0, 0.25 + 0.25 * hits)  # 1→0.50, 2→0.75, 3→1.00
            out.append((domain, conf))

    # Sort most confident first for stable merges/printing
    out.sort(key=lambda x: x[1], reverse=True)
    return out


def _merge_confidence_json(old: Any, new: dict[str, float]) -> str:
    """Merge a JSON object of {tag: confidence} by max()."""
    base: dict[str, float] = {}
    if isinstance(old, str) and old.strip():
        try:
            parsed = json.loads(old)
            if isinstance(parsed, dict):
                base = {str(k): float(v) for k, v in parsed.items()}
        except Exception:
            base = {}
    for k, v in (new or {}).items():
        try:
            base[k] = max(float(base.get(k, 0.0)), float(v))
        except Exception:
            base[k] = float(v)
    return json.dumps(base, sort_keys=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

def _uid() -> str:
    return str(uuid.uuid4())

def _temporal_score(created_at: str) -> float:
    """Decay score: 1.0 today → ~0.3 at 30 days → ~0.05 at 90 days."""
    try:
        dt = datetime.fromisoformat(created_at.replace(" ", "T"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age_days = (datetime.now(timezone.utc) - dt).days
        return math.exp(-age_days / 30.0)
    except Exception:
        return 0.5

def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token."""
    return max(1, len(text) // 4)

def _normalize_text(text: str) -> str:
    """Normalize text for dedup comparisons."""
    t = text.strip().lower()
    t = re.sub(r"\s+", " ", t)
    # normalize some punctuation spacing
    t = t.replace("–", "-").replace("—", "-")
    return t

def _json_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value.strip():
        try:
            return json.loads(value)
        except Exception:
            return []
    return []

def _json_union(a: Any, b: Any) -> str:
    """Union two JSON-encoded arrays, preserving order roughly."""
    aa = _json_list(a)
    bb = _json_list(b)
    seen = set()
    out = []
    for x in aa + bb:
        key = json.dumps(x, sort_keys=True) if isinstance(x, (dict, list)) else str(x)
        if key not in seen:
            seen.add(key)
            out.append(x)
    return json.dumps(out)

# ── Entity Extraction (regex-based, no NLP dependency) ───────────────────────
_PLACE_WORDS = {
    "disney", "coronado springs", "disneyworld", "disney world", "mobile", "rdu",
    "cary", "raleigh", "durham", "north carolina", "nc", "alabama", "al",
}
_PROJECT_WORDS = {
    "kanban", "bluebubbles", "n8n", "heartbeat", "openclaw", "memory", "delta-check",
    "himalaya", "icalpal", "rem cli", "home assistant",
}
_PERSON_PATTERNS = [
    r"\b(Sean|wife|Reynolds|Jarvis)\b",
]

def _extract_entities_basic(text: str) -> list[dict]:
    """Extract entity mentions from text using regex + keyword lists."""
    found: list[dict] = []
    lower = text.lower()

    for place in _PLACE_WORDS:
        if place in lower:
            found.append({"name": place.title(), "entity_type": "place"})

    for proj in _PROJECT_WORDS:
        if proj in lower:
            found.append({"name": proj, "entity_type": "project"})

    for pat in _PERSON_PATTERNS:
        for m in re.finditer(pat, text):
            found.append({"name": m.group(1), "entity_type": "person"})

    # Deduplicate by name
    seen: set[str] = set()
    unique: list[dict] = []
    for e in found:
        key = e["name"].lower()
        if key not in seen:
            seen.add(key)
            unique.append(e)

    return unique

# ── MemorySystem ──────────────────────────────────────────────────────────────
class MemorySystem:
    """
    Primary interface for the OpenClaw memory database.

    Parameters
    ----------
    db_path : Path | str | None
        Override default DB location (useful for testing).
    weights : dict
        Hybrid scoring weights.  Keys: semantic, keyword, temporal, importance.
    """

    DEFAULTS = dict(
        w_semantic   = 0.40,
        w_keyword    = 0.30,
        w_temporal   = 0.15,
        w_importance = 0.15,
    )

    def __init__(
        self,
        db_path: Path | str | None = None,
        weights: dict | None = None,
    ):
        self.db_path = Path(db_path) if db_path else DB_PATH
        w = {**self.DEFAULTS, **(weights or {})}
        self.w_semantic   = w["w_semantic"]
        self.w_keyword    = w["w_keyword"]
        self.w_temporal   = w["w_temporal"]
        self.w_importance = w["w_importance"]
        self._ensure_db()

    # ── Connection ────────────────────────────────────────────────────────────
    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        _load_vec_ext(conn)
        return conn

    def _ensure_db(self):
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Memory DB not found at {self.db_path}. "
                "Run memory_setup.py first."
            )

        # Lightweight, backward-compatible migration: ensure auto_tag_confidence exists.
        # (memory_setup.py also handles this; but store/search should not break if
        # a user upgrades code without re-running setup.)
        try:
            with sqlite3.connect(str(self.db_path)) as conn:
                cur = conn.cursor()
                cur.execute("PRAGMA table_info(memories)")
                cols = {r[1] for r in cur.fetchall()}
                if "auto_tag_confidence" not in cols:
                    cur.execute("ALTER TABLE memories ADD COLUMN auto_tag_confidence TEXT")
                    conn.commit()
        except Exception:
            # If migration fails, continue; code will degrade gracefully.
            pass

    # ── Store ─────────────────────────────────────────────────────────────────
    def store(
        self,
        content: str,
        *,
        content_type: str = "fact",      # fact | event | opinion | entity | log
        source: str = "manual",
        source_date: str | None = None,
        importance: float = 0.5,
        confidence: float = 1.0,
        tags: list[str] | None = None,
        entity_names: list[str] | None = None,
        memory_id: str | None = None,
        dedup: bool = True,
        fuzzy_dedup: bool = True,
        fuzzy_threshold: float = 0.97,
    ) -> str:
        """
        Store a memory. Returns the memory ID.

        Dedup behavior (default on):
        - Exact dedup: if an identical (content, content_type) already exists, merge tags/entities
          and bump importance/confidence; do not create a second row.
        - Fuzzy dedup (optional): if a near-identical memory exists, treat it as the same memory.

        Entity names in `entity_names` are upserted into the entities table
        and linked to this memory.
        """

        content_clean = content.strip()
        if not content_clean:
            raise ValueError("content cannot be empty")

        # Auto-detect broad domain tags
        user_tags = [t.strip() for t in (tags or []) if t and t.strip()]
        auto = detect_domains(content_clean)
        auto_tags = [d for d, _ in auto]
        # Merge: user-provided tags first (preserve intent), then auto-tags.
        merged_tags_list: list[str] = []
        seen = set()
        for t in user_tags + auto_tags:
            if t not in seen:
                seen.add(t)
                merged_tags_list.append(t)

        tags_json = json.dumps(merged_tags_list)
        auto_tag_conf = {d: float(c) for d, c in auto}

        # Resolve / create entities (cheap; done even for dedup updates)
        entity_ids: list[str] = []
        auto_entities = _extract_entities_basic(content_clean)
        all_entity_hints: list[dict] = []
        for n in (entity_names or []):
            all_entity_hints.append({"name": n, "entity_type": "concept"})
        for e in auto_entities:
            names_lower = {h["name"].lower() for h in all_entity_hints}
            if e["name"].lower() not in names_lower:
                all_entity_hints.append(e)

        with self._conn() as conn:
            cur = conn.cursor()

            # Detect schema support for auto_tag_confidence (backward compatible)
            has_auto_col = False
            try:
                cur.execute("PRAGMA table_info(memories)")
                has_auto_col = any(r[1] == "auto_tag_confidence" for r in cur.fetchall())
            except Exception:
                has_auto_col = False

            for hint in all_entity_hints:
                eid = self._upsert_entity(cur, hint["name"], hint["entity_type"])
                entity_ids.append(eid)

            entities_json = json.dumps(entity_ids)

            # 1) Exact dedup
            if dedup:
                cur.execute(
                    "SELECT id, tags, entities, importance, confidence, embedding, auto_tag_confidence "
                    "FROM memories WHERE content=? AND content_type=? LIMIT 1",
                    (content_clean, content_type),
                )
                row = cur.fetchone()
                if row:
                    merged_tags = _json_union(row["tags"], tags_json)
                    merged_entities = _json_union(row["entities"], entities_json)
                    new_importance = max(float(row["importance"] or 0.0), importance)
                    new_confidence = max(float(row["confidence"] or 0.0), confidence)
                    emb = row["embedding"] or _embed(content_clean)

                    # Merge auto-tag confidences when supported by schema
                    merged_auto_conf = None
                    try:
                        merged_auto_conf = _merge_confidence_json(row["auto_tag_confidence"], auto_tag_conf)
                    except Exception:
                        merged_auto_conf = None

                    if merged_auto_conf is not None:
                        cur.execute(
                            "UPDATE memories SET tags=?, entities=?, importance=?, confidence=?, embedding=?, auto_tag_confidence=?, updated_at=datetime('now') WHERE id=?",
                            (merged_tags, merged_entities, new_importance, new_confidence, emb, merged_auto_conf, row["id"]),
                        )
                    else:
                        cur.execute(
                            "UPDATE memories SET tags=?, entities=?, importance=?, confidence=?, embedding=?, updated_at=datetime('now') WHERE id=?",
                            (merged_tags, merged_entities, new_importance, new_confidence, emb, row["id"]),
                        )

                    conn.commit()
                    return str(row["id"])

            # 2) Fuzzy dedup (near-identical strings)
            if dedup and fuzzy_dedup:
                try:
                    candidates = self.search(
                        content_clean,
                        top_k=5,
                        content_types=[content_type],
                        include_events=False,
                        include_opinions=False,
                    )
                    n_new = _normalize_text(content_clean)
                    for c in candidates:
                        n_old = _normalize_text(c["content"])
                        ratio = SequenceMatcher(a=n_new, b=n_old).ratio()
                        if ratio >= fuzzy_threshold:
                            # Treat as same memory; merge metadata
                            cur.execute(
                                "SELECT id, tags, entities, importance, confidence, embedding, auto_tag_confidence "
                                "FROM memories WHERE id=? LIMIT 1",
                                (c["id"],),
                            )
                            row = cur.fetchone()
                            if row:
                                merged_tags = _json_union(row["tags"], tags_json)
                                merged_entities = _json_union(row["entities"], entities_json)
                                new_importance = max(float(row["importance"] or 0.0), importance)
                                new_confidence = max(float(row["confidence"] or 0.0), confidence)
                                emb = row["embedding"] or _embed(content_clean)

                                merged_auto_conf = None
                                try:
                                    merged_auto_conf = _merge_confidence_json(row["auto_tag_confidence"], auto_tag_conf)
                                except Exception:
                                    merged_auto_conf = None

                                if merged_auto_conf is not None:
                                    cur.execute(
                                        "UPDATE memories SET tags=?, entities=?, importance=?, confidence=?, embedding=?, auto_tag_confidence=?, updated_at=datetime('now') WHERE id=?",
                                        (merged_tags, merged_entities, new_importance, new_confidence, emb, merged_auto_conf, row["id"]),
                                    )
                                else:
                                    cur.execute(
                                        "UPDATE memories SET tags=?, entities=?, importance=?, confidence=?, embedding=?, updated_at=datetime('now') WHERE id=?",
                                        (merged_tags, merged_entities, new_importance, new_confidence, emb, row["id"]),
                                    )

                                conn.commit()
                                return str(row["id"])
                except Exception:
                    # If search/embedder isn't available, fall back to insert.
                    pass

            # Not a duplicate → insert new memory
            mid = memory_id or _uid()
            embedding = _embed(content_clean)

            if has_auto_col:
                cur.execute("""
                    INSERT INTO memories
                        (id, content, content_type, source, source_date,
                         importance, confidence, tags, entities, embedding,
                         auto_tag_confidence,
                         created_at, updated_at)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,datetime('now'),datetime('now'))
                    ON CONFLICT(id) DO UPDATE SET
                        content      = excluded.content,
                        content_type = excluded.content_type,
                        importance   = excluded.importance,
                        confidence   = excluded.confidence,
                        tags         = excluded.tags,
                        entities     = excluded.entities,
                        embedding    = excluded.embedding,
                        auto_tag_confidence = excluded.auto_tag_confidence,
                        updated_at   = datetime('now')
                """, (
                    mid, content_clean, content_type, source,
                    source_date or datetime.now().strftime("%Y-%m-%d"),
                    importance, confidence,
                    tags_json, entities_json, embedding,
                    json.dumps(auto_tag_conf, sort_keys=True),
                ))
            else:
                cur.execute("""
                    INSERT INTO memories
                        (id, content, content_type, source, source_date,
                         importance, confidence, tags, entities, embedding,
                         created_at, updated_at)
                    VALUES (?,?,?,?,?,?,?,?,?,?,datetime('now'),datetime('now'))
                    ON CONFLICT(id) DO UPDATE SET
                        content      = excluded.content,
                        content_type = excluded.content_type,
                        importance   = excluded.importance,
                        confidence   = excluded.confidence,
                        tags         = excluded.tags,
                        entities     = excluded.entities,
                        embedding    = excluded.embedding,
                        updated_at   = datetime('now')
                """, (
                    mid, content_clean, content_type, source,
                    source_date or datetime.now().strftime("%Y-%m-%d"),
                    importance, confidence,
                    tags_json, entities_json, embedding,
                ))

            conn.commit()

        return mid

    def store_entity(
        self,
        name: str,
        entity_type: str,
        *,
        description: str = "",
        properties: dict | None = None,
        aliases: list[str] | None = None,
        confidence: float = 1.0,
    ) -> str:
        """Upsert an entity record.  Returns entity ID."""
        with self._conn() as conn:
            cur = conn.cursor()
            eid = self._upsert_entity(
                cur, name, entity_type,
                description=description,
                properties=properties,
                aliases=aliases,
                confidence=confidence,
            )
            conn.commit()
        return eid

    def store_relationship(
        self,
        source_name: str,
        target_name: str,
        relationship: str,
        *,
        strength: float = 0.8,
        properties: dict | None = None,
    ) -> str:
        """Create a directed relationship between two entities."""
        with self._conn() as conn:
            cur = conn.cursor()
            sid = self._upsert_entity(cur, source_name, "concept")
            tid = self._upsert_entity(cur, target_name, "concept")
            rid = _uid()
            cur.execute("""
                INSERT INTO relationships
                    (id, source_id, target_id, relationship, strength, properties)
                VALUES (?,?,?,?,?,?)
                ON CONFLICT(source_id, target_id, relationship) DO UPDATE SET
                    strength   = excluded.strength,
                    properties = excluded.properties
            """, (
                rid, sid, tid, relationship, strength,
                json.dumps(properties or {}),
            ))
            conn.commit()
        return rid

    def store_event(
        self,
        title: str,
        *,
        description: str = "",
        start_date: str | None = None,
        end_date: str | None = None,
        location: str | None = None,
        importance: float = 0.5,
        status: str = "upcoming",
        tags: list[str] | None = None,
        entity_names: list[str] | None = None,
        source: str = "manual",
    ) -> str:
        """Store a calendar event / deadline."""
        with self._conn() as conn:
            cur = conn.cursor()
            entity_ids = [
                self._upsert_entity(cur, n, "concept")
                for n in (entity_names or [])
            ]
            eid = _uid()
            cur.execute("""
                INSERT INTO events
                    (id, title, description, start_date, end_date, location,
                     importance, status, entities, tags, source)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT DO NOTHING
            """, (
                eid, title, description, start_date, end_date, location,
                importance, status,
                json.dumps(entity_ids),
                json.dumps(tags or []),
                source,
            ))
            conn.commit()
        return eid

    def store_opinion(
        self,
        subject: str,
        opinion: str,
        *,
        category: str = "general",
        confidence: float = 0.8,
        entity_names: list[str] | None = None,
        source: str = "manual",
    ) -> str:
        """Store a preference or observation."""
        with self._conn() as conn:
            cur = conn.cursor()
            entity_ids = [
                self._upsert_entity(cur, n, "concept")
                for n in (entity_names or [])
            ]
            oid = _uid()
            cur.execute("""
                INSERT INTO opinions
                    (id, subject, opinion, category, confidence, entities, source)
                VALUES (?,?,?,?,?,?,?)
            """, (
                oid, subject, opinion, category, confidence,
                json.dumps(entity_ids), source,
            ))
            conn.commit()
        return oid

    # ── Entity upsert (internal) ──────────────────────────────────────────────
    def _upsert_entity(
        self,
        cur: sqlite3.Cursor,
        name: str,
        entity_type: str,
        *,
        description: str = "",
        properties: dict | None = None,
        aliases: list[str] | None = None,
        confidence: float = 1.0,
    ) -> str:
        cur.execute(
            "SELECT id FROM entities WHERE name=? AND entity_type=?",
            (name, entity_type),
        )
        row = cur.fetchone()
        if row:
            return row[0]
        eid = _uid()
        cur.execute("""
            INSERT INTO entities
                (id, name, entity_type, aliases, description, properties, confidence)
            VALUES (?,?,?,?,?,?,?)
            ON CONFLICT(name, entity_type) DO UPDATE SET
                description = COALESCE(excluded.description, description),
                updated_at  = datetime('now')
        """, (
            eid, name, entity_type,
            json.dumps(aliases or []),
            description,
            json.dumps(properties or {}),
            confidence,
        ))
        return eid

    # ── Search ────────────────────────────────────────────────────────────────
    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        content_types: list[str] | None = None,
        min_importance: float = 0.0,
        include_events: bool = True,
        include_opinions: bool = True,
        include_entities: bool = True,
    ) -> list[dict]:
        """
        Hybrid search: semantic (if available) + FTS5 keyword + temporal + importance.

        Returns list of result dicts sorted by descending hybrid score.
        """
        results: dict[str, dict] = {}   # id → result dict

        query_emb = _embed(query)

        with self._conn() as conn:
            cur = conn.cursor()

            # ── 1. FTS5 keyword search ────────────────────────────────────
            type_filter = ""
            type_args: list = []
            if content_types:
                placeholders = ",".join("?" * len(content_types))
                type_filter = f"AND m.content_type IN ({placeholders})"
                type_args = list(content_types)

            cur.execute(f"""
                SELECT m.id, m.content, m.content_type, m.source, m.source_date,
                       m.importance, m.confidence, m.tags, m.entities,
                       m.auto_tag_confidence,
                       m.embedding, m.created_at,
                       rank AS fts_rank
                FROM memories_fts
                JOIN memories m ON memories_fts.rowid = m.rowid
                WHERE memories_fts MATCH ?
                  AND m.importance >= ?
                  {type_filter}
                ORDER BY rank
                LIMIT ?
            """, [_fts_escape(query), min_importance] + type_args + [top_k * 3])

            for row in cur.fetchall():
                d = dict(row)
                # FTS rank is negative; normalise to 0-1
                fts_score = 1.0 / (1.0 + abs(d.pop("fts_rank", 0) or 0))
                d["keyword_score"] = fts_score
                d["semantic_score"] = 0.0
                results[d["id"]] = d

            # ── 2. All-rows semantic search (fallback when sqlite-vec absent) ─
            # Load all embeddings and compute cosine similarity in Python
            if query_emb:
                cur.execute("""
                    SELECT id, content, content_type, source, source_date,
                           importance, confidence, tags, entities, auto_tag_confidence,
                           embedding, created_at
                    FROM memories
                    WHERE embedding IS NOT NULL
                      AND importance >= ?
                """, (min_importance,))

                candidates: list[tuple[str, bytes, dict]] = []
                for row in cur.fetchall():
                    d = dict(row)
                    emb = d.pop("embedding")
                    if emb and len(emb) == EMBEDDING_DIM * 4:
                        candidates.append((d["id"], emb, d))

                # Score + merge
                for mid, emb, d in candidates:
                    sim = _cosine(query_emb, emb)
                    if mid in results:
                        results[mid]["semantic_score"] = sim
                    elif sim > 0.25:   # threshold to avoid noise
                        d["semantic_score"] = sim
                        d["keyword_score"]  = 0.0
                        results[mid] = d

            # ── 3. Search events ──────────────────────────────────────────
            if include_events:
                cur.execute("""
                    SELECT e.id, e.title, e.description, e.start_date, e.end_date,
                           e.location, e.importance, e.status, e.entities, e.tags,
                           e.source, e.created_at,
                           rank AS fts_rank
                    FROM events_fts
                    JOIN events e ON events_fts.rowid = e.rowid
                    WHERE events_fts MATCH ?
                    ORDER BY rank
                    LIMIT ?
                """, [_fts_escape(query), top_k])

                for row in cur.fetchall():
                    d = dict(row)
                    fts_score = 1.0 / (1.0 + abs(d.pop("fts_rank", 0) or 0))
                    event_id = "evt_" + d["id"]
                    # Format as a memory-compatible structure
                    content = (
                        f"[EVENT] {d['title']}"
                        + (f" — {d['description']}" if d.get("description") else "")
                        + (f" | Date: {d['start_date']}" if d.get("start_date") else "")
                        + (f"–{d['end_date']}" if d.get("end_date") else "")
                        + (f" | Location: {d['location']}" if d.get("location") else "")
                        + (f" | Status: {d['status']}" if d.get("status") else "")
                    )
                    results[event_id] = {
                        "id": event_id,
                        "content": content,
                        "content_type": "event",
                        "importance": d["importance"],
                        "confidence": 1.0,
                        "keyword_score": fts_score,
                        "semantic_score": 0.0,
                        "created_at": d["created_at"],
                        "tags": d.get("tags", "[]"),
                        "source": d.get("source", ""),
                    }

            # ── 4. Search opinions ────────────────────────────────────────
            if include_opinions:
                cur.execute("""
                    SELECT o.id, o.subject, o.opinion, o.category,
                           o.confidence, o.created_at,
                           rank AS fts_rank
                    FROM opinions_fts
                    JOIN opinions o ON opinions_fts.rowid = o.rowid
                    WHERE opinions_fts MATCH ?
                    ORDER BY rank
                    LIMIT ?
                """, [_fts_escape(query), top_k])

                for row in cur.fetchall():
                    d = dict(row)
                    fts_score = 1.0 / (1.0 + abs(d.pop("fts_rank", 0) or 0))
                    oid = "opin_" + d["id"]
                    content = f"[PREFERENCE] {d['subject']}: {d['opinion']} (confidence={d['confidence']})"
                    results[oid] = {
                        "id": oid,
                        "content": content,
                        "content_type": "opinion",
                        "importance": d["confidence"] * 0.6,
                        "confidence": d["confidence"],
                        "keyword_score": fts_score,
                        "semantic_score": 0.0,
                        "created_at": d["created_at"],
                        "tags": "[]",
                        "source": "opinions",
                    }

            # ── 5. Entity search ──────────────────────────────────────────
            if include_entities:
                cur.execute("""
                    SELECT e.id, e.name, e.entity_type, e.description,
                           e.aliases, e.properties, e.confidence, e.created_at,
                           rank AS fts_rank
                    FROM entities_fts
                    JOIN entities e ON entities_fts.rowid = e.rowid
                    WHERE entities_fts MATCH ?
                    ORDER BY rank
                    LIMIT ?
                """, [_fts_escape(query), top_k])

                for row in cur.fetchall():
                    d = dict(row)
                    fts_score = 1.0 / (1.0 + abs(d.pop("fts_rank", 0) or 0))
                    eid = "ent_" + d["id"]
                    content = (
                        f"[ENTITY:{d['entity_type'].upper()}] {d['name']}"
                        + (f" — {d['description']}" if d.get("description") else "")
                    )
                    results[eid] = {
                        "id": eid,
                        "content": content,
                        "content_type": "entity",
                        "importance": d["confidence"] * 0.5,
                        "confidence": d["confidence"],
                        "keyword_score": fts_score,
                        "semantic_score": 0.0,
                        "created_at": d["created_at"],
                        "tags": "[]",
                        "source": "entities",
                    }

        # ── 6. Hybrid scoring & sort ──────────────────────────────────────────
        scored: list[dict] = []
        for r in results.values():
            t_score = _temporal_score(r.get("created_at", "2026-01-01"))

            # Boost items that look like explicit decisions / conclusions.
            decision_boost = 0.0
            try:
                c_lower = str(r.get("content", "")).lower()
                if any(p in c_lower for p in _DECISION_PHRASES):
                    decision_boost = 0.20
            except Exception:
                decision_boost = 0.0

            imp = float(r.get("importance", 0.5) or 0.5)
            imp = min(1.0, imp + decision_boost)

            hybrid  = (
                r.get("semantic_score",  0.0) * self.w_semantic
                + r.get("keyword_score", 0.0) * self.w_keyword
                + t_score                     * self.w_temporal
                + imp                         * self.w_importance
            )
            r["temporal_score"] = t_score
            r["hybrid_score"]   = hybrid
            scored.append(r)

        scored.sort(key=lambda x: x["hybrid_score"], reverse=True)

        # Update access counts
        top_ids = [r["id"] for r in scored[:top_k] if not r["id"].startswith(("evt_", "opin_", "ent_"))]
        if top_ids:
            with self._conn() as conn:
                conn.executemany(
                    "UPDATE memories SET access_count=access_count+1, last_accessed=datetime('now') WHERE id=?",
                    [(mid,) for mid in top_ids],
                )

        return scored[:top_k]

    # ── Get Context ───────────────────────────────────────────────────────────
    def get_context(
        self,
        query: str,
        *,
        budget: int = 2000,        # max tokens to return (string mode)
        top_k: int = 15,
        preamble: str = "",
        include_metadata: bool = False,
        structured: bool = False,
    ) -> Any:
        """Return context relevant to `query`.

        - structured=False (default): returns a formatted bullet-list string.
        - structured=True: returns a list of dicts:
            {content, source, date, confidence}

        Notes:
        - Decision-like items are boosted in `search()` scoring.
        - Confidence is adjusted by a temporal decay factor (recent > old).
        """
        results = self.search(query, top_k=top_k)
        if not results:
            return [] if structured else ""

        if structured:
            items: list[dict] = []
            for r in results:
                # temporal decay factor: keep within [0.5, 1.0]
                t = float(r.get("temporal_score", _temporal_score(r.get("created_at", ""))) or 0.0)
                t_factor = 0.5 + 0.5 * max(0.0, min(1.0, t))
                base_conf = float(r.get("confidence", 1.0) or 1.0)
                conf = max(0.0, min(1.0, base_conf * t_factor))

                items.append({
                    "content": r.get("content", ""),
                    "source": r.get("source", ""),
                    "date": r.get("source_date") or r.get("created_at"),
                    "confidence": conf,
                })
            return items

        # String formatting mode (backward compatible)
        lines: list[str] = []
        if preamble:
            lines.append(preamble)
            lines.append("")

        token_used = _estimate_tokens("\n".join(lines))

        for r in results:
            content = r["content"]
            meta = ""
            if include_metadata:
                ts = r.get("hybrid_score", 0)
                meta = f" [score={ts:.2f}, importance={r.get('importance', 0):.1f}]"

            snippet = f"• {content}{meta}"
            cost = _estimate_tokens(snippet)
            if token_used + cost > budget:
                break
            lines.append(snippet)
            token_used += cost

        return "\n".join(lines)

    # ── Extract from conversation ─────────────────────────────────────────────
    def extract_from_conversation(
        self,
        conversation: str,
        *,
        source: str = "conversation",
        base_importance: float = 0.5,
        auto_store: bool = True,
    ) -> list[dict]:
        """
        Extract facts, entities, and events from conversation text
        and optionally store them.

        Uses pattern-based extraction (no NLP dependency required).
        Returns list of extracted items.
        """
        extracted: list[dict] = []

        # ── Pattern: Dates / upcoming events ─────────────────────────────────
        date_patterns = [
            (r"((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}(?:–|-|to|through)\s*(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+)?\d{1,2},?\s*\d{4})",
             "event_date_range"),
            (r"(\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2}(?::\d{2})?)?)", "iso_date"),
            (r"((?:next|this|coming)\s+(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|week|month|year))",
             "relative_date"),
        ]
        for pattern, dtype in date_patterns:
            for m in re.finditer(pattern, conversation, re.IGNORECASE):
                ctx_start = max(0, m.start() - 80)
                ctx_end   = min(len(conversation), m.end() + 80)
                context   = conversation[ctx_start:ctx_end].strip()
                item = {
                    "type": "temporal",
                    "date": m.group(1),
                    "context": context,
                    "importance": base_importance + 0.2,
                }
                extracted.append(item)
                if auto_store:
                    self.store(
                        context,
                        content_type="fact",
                        source=source,
                        importance=base_importance + 0.2,
                        tags=["date", dtype],
                    )

        # ── Pattern: Named entities ───────────────────────────────────────────
        name_patterns = [
            (r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", "person"),
            (r"\b(Disney(?:\s+World)?|Coronado Springs|Home Assistant|OpenClaw)\b", "place_or_project"),
        ]
        for pattern, etype in name_patterns:
            for m in re.finditer(pattern, conversation):
                name = m.group(1)
                item = {"type": "entity", "name": name, "entity_type": etype}
                extracted.append(item)
                if auto_store:
                    self.store_entity(name, etype)

        # ── Pattern: Factual statements with keywords ─────────────────────────
        fact_patterns = [
            r"(?:trip|vacation|visit|travel(?:ing)?)\s+(?:to|from|at)\s+\S+",
            r"(?:is|are|was|were)\s+(?:working|staying|living|located)\s+(?:at|in|on)\s+\S+",
            r"(?:appointment|reservation|booking|confirmation)\s+(?:at|for|on)\b",
            r"(?:preference|prefer|like|dislike|hate|love|enjoy)\s+\w+",
            r"wife\s+(?:travels?|returns?|departs?|arrives?|is)\b",
            r"Disney\s+\w+",
        ]
        for pattern in fact_patterns:
            for m in re.finditer(pattern, conversation, re.IGNORECASE):
                ctx_start = max(0, m.start() - 40)
                ctx_end   = min(len(conversation), m.end() + 100)
                context   = conversation[ctx_start:ctx_end].strip()
                if len(context) > 20:
                    item = {"type": "fact", "content": context, "importance": base_importance}
                    extracted.append(item)
                    if auto_store:
                        self.store(
                            context,
                            content_type="fact",
                            source=source,
                            importance=base_importance,
                        )

        return extracted

    # ── Convenience queries ───────────────────────────────────────────────────
    def get_entities(self, entity_type: str | None = None) -> list[dict]:
        """Return all entities, optionally filtered by type."""
        with self._conn() as conn:
            cur = conn.cursor()
            if entity_type:
                cur.execute(
                    "SELECT * FROM entities WHERE entity_type=? ORDER BY name",
                    (entity_type,),
                )
            else:
                cur.execute("SELECT * FROM entities ORDER BY entity_type, name")
            return [dict(r) for r in cur.fetchall()]

    def get_relationships(self, entity_name: str) -> list[dict]:
        """Return all relationships for a named entity."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute("""
                SELECT r.*, es.name AS source_name, et.name AS target_name
                FROM relationships r
                JOIN entities es ON r.source_id = es.id
                JOIN entities et ON r.target_id = et.id
                WHERE es.name=? OR et.name=?
                ORDER BY r.strength DESC
            """, (entity_name, entity_name))
            return [dict(r) for r in cur.fetchall()]

    def get_upcoming_events(self, days: int = 30) -> list[dict]:
        """Return events with start_date in the next N days."""
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute("""
                SELECT * FROM events
                WHERE start_date >= date('now')
                  AND start_date <= date('now', ?)
                  AND status NOT IN ('completed', 'cancelled')
                ORDER BY start_date ASC
            """, (f"+{days} days",))
            return [dict(r) for r in cur.fetchall()]

    def stats(self) -> dict:
        """Return row counts and DB metadata."""
        with self._conn() as conn:
            cur = conn.cursor()
            tables = ["memories", "entities", "relationships", "events", "opinions"]
            counts = {}
            for t in tables:
                cur.execute(f"SELECT COUNT(*) FROM {t}")
                counts[t] = cur.fetchone()[0]
        size = self.db_path.stat().st_size
        return {
            "counts": counts,
            "db_size_bytes": size,
            "db_size_kb": round(size / 1024, 1),
            "has_embedder": _get_embedder() is not None,
            "has_vec": _has_vec,
            "db_path": str(self.db_path),
        }


# ── FTS5 query helper ─────────────────────────────────────────────────────────
def _fts_escape(query: str) -> str:
    """
    Turn a free-form query into an FTS5 MATCH expression.
    Joins words with AND and escapes special chars.
    """
    words = re.findall(r'\w+', query)
    if not words:
        return '""'
    # Wrap each word; FTS5 interprets bare tokens as prefix matches
    return " AND ".join(f'"{w}"' for w in words if len(w) > 2)


# ── CLI interface ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Memory System CLI")
    sub = parser.add_subparsers(dest="cmd")

    # store
    p_store = sub.add_parser("store", help="Store a memory")
    p_store.add_argument("content")
    p_store.add_argument("--importance", type=float, default=0.5)
    p_store.add_argument("--tags", nargs="*", default=[])
    p_store.add_argument("--type", default="fact", dest="content_type")

    # search
    p_search = sub.add_parser("search", help="Search memories")
    p_search.add_argument("query")
    p_search.add_argument("--top", type=int, default=5)

    # context
    p_ctx = sub.add_parser("context", help="Get context for a query")
    p_ctx.add_argument("query")
    p_ctx.add_argument("--budget", type=int, default=2000)

    # stats
    sub.add_parser("stats", help="Show database statistics")

    args = parser.parse_args()
    ms = MemorySystem()

    if args.cmd == "store":
        mid = ms.store(args.content, importance=args.importance, tags=args.tags, content_type=args.content_type)
        print(f"Stored: {mid}")
    elif args.cmd == "search":
        for r in ms.search(args.query, top_k=args.top):
            print(f"[{r['hybrid_score']:.3f}] {r['content'][:120]}")
    elif args.cmd == "context":
        print(ms.get_context(args.query, budget=args.budget))
    elif args.cmd == "stats":
        s = ms.stats()
        for k, v in s.items():
            print(f"  {k}: {v}")
    else:
        parser.print_help()
