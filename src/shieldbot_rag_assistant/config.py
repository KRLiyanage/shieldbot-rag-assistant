"""Central settings. Everything else imports from here."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # dotenv optional for offline steps (ingest/chunking)
    pass

# Project root = .../shieldbot-rag-assistant  (this file is src/shieldbot_rag_assistant/config.py)
ROOT = Path(__file__).resolve().parents[2]
KB_DIR = ROOT / "data" / "ceylon_shield_knowledge_base"
EVAL_CSV = ROOT / "eval" / "shieldbot_evaluation_set.csv"
LOG_DIR = ROOT / "logs"
RESULTS_DIR = ROOT / "eval" / "results"
CACHE_DIR = ROOT / ".cache"       # embeddings cache (git-ignored)

# Models come from .env so they are easy to change
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-5.4-mini")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", CHAT_MODEL)   # LLM-as-a-judge (optionally a stronger model)

# Chunking
MAX_CHUNK_CHARS = 1500      # tables are never split, even if longer

# Retrieval
RRF_K = 60                  # Reciprocal Rank Fusion constant
TOP_K_VECTOR = 15
TOP_K_BM25 = 15
TOP_K_RERANK_INPUT = 20
TOP_K_FINAL = 5

# Answering
MIN_RERANK_SCORE = 3        # if the best chunk scores below this (0-10) -> "I don't know"
MAX_CONTEXT_CHUNKS = 8
