"""
Constants used across the homework.

One place for "magic numbers" so we don't hunt them down across files.
"""
from pathlib import Path

ROOT = Path(__file__).parent
TEMPLATE_DIR = ROOT.parent / "homework" / "template"

CORPUS_CACHE = TEMPLATE_DIR / "cache" / "corpus.json"
EMBED_CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"

EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536
EMBED_PRICE_PER_1M_TOKENS = 0.02
EMBED_BATCH_SIZE = 256

SIZES = [1_000, 10_000, 100_000, 300_000]
TOP_K = 10
SEED = 42

BM25_K = 200
DENSE_K = 200
RRF_K = 60
DENSE_WEIGHT = 2.0
BM25_WEIGHT = 1.0
