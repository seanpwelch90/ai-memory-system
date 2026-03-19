# AI Memory System

A production-ready memory system with semantic search, hybrid scoring, and SQLite storage. Designed for AI assistants that need long-term context retrieval.

## Features

- **Hybrid Retrieval**: Combines semantic similarity, keyword matching, temporal recency, and importance weighting
- **Graceful Degradation**: Works with or without embedding models (sentence-transformers)
- **SQLite-backed**: Simple, portable, no external DB required
- **Optional Vector Acceleration**: Uses sqlite-vec for fast similarity search when available

## Installation

```bash
pip install -r requirements.txt
```

For semantic embeddings, install with:
```bash
pip install sentence-transformers
```

For vector acceleration, install sqlite-vec:
```bash
pip install sqlite-vec
```

## Usage

```python
from memory_system import MemorySystem

ms = MemorySystem()

# Store memories with importance (0-1) and optional tags
ms.store("Disney trip is March 27 – April 1", importance=0.9, tags=["disney", "travel"])

# Semantic search
results = ms.search("When is Disney trip?")

# Get context for LLM prompts
context = ms.get_context("planning", budget=2000)
```

## Scoring Algorithm

```
score = (semantic × 0.4) + (keyword × 0.25) + (temporal × 0.2) + (importance × 0.15)
```

- **Semantic**: Cosine similarity via embeddings (optional)
- **Keyword**: TF-IDF style word overlap
- **Temporal**: Recency boost (newer = higher)
- **Importance**: User-specified importance (0-1)

## API

| Method | Description |
|--------|-------------|
| `store(text, importance, tags)` | Store a memory with metadata |
| `search(query, limit)` | Search memories |
| `get_context(query, budget)` | Get combined context for LLM |
| `extract_from_conversation(text)` | Auto-extract facts from conversation |

## Requirements

- Python 3.10+
- SQLite3 (stdlib)
- Optional: sentence-transformers (for semantic search)
- Optional: sqlite-vec (for vector acceleration)

## License

MIT
