"""
OpenAI embeddings with batched calls, retry, and on-disk cache.

Usage as a script: bootstraps the embedding cache for the full 300K pool.
Usage as a module: embed_texts() / load_cached_embeddings() / embed_queries().
"""
import json
import os
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError, APIError
from tqdm import tqdm

import config

load_dotenv(config.ROOT / ".env")


def get_client() -> OpenAI:
    key = os.environ.get("OPENAI_API_KEY")
    if not key or not key.startswith("sk-"):
        raise RuntimeError(
            f"OPENAI_API_KEY missing or invalid. Put it in {config.ROOT / '.env'}"
        )
    return OpenAI(api_key=key)


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def embed_texts(
    texts: list[str],
    client: OpenAI | None = None,
    batch_size: int = config.EMBED_BATCH_SIZE,
    show_progress: bool = True,
) -> np.ndarray:
    """Embed a list of texts. Returns L2-normalized float32 array (N, EMBED_DIM)."""
    if client is None:
        client = get_client()

    out = np.empty((len(texts), config.EMBED_DIM), dtype=np.float32)
    iterator = range(0, len(texts), batch_size)
    if show_progress:
        iterator = tqdm(iterator, total=(len(texts) + batch_size - 1) // batch_size,
                        desc="embedding", unit="batch")

    for start in iterator:
        batch = texts[start:start + batch_size]
        vectors = _embed_batch_with_retry(client, batch)
        out[start:start + len(batch)] = vectors

    return _normalize(out)


def _embed_batch_with_retry(client: OpenAI, batch: list[str], max_attempts: int = 6) -> np.ndarray:
    for attempt in range(max_attempts):
        try:
            resp = client.embeddings.create(model=config.EMBED_MODEL, input=batch)
            return np.array([d.embedding for d in resp.data], dtype=np.float32)
        except (RateLimitError, APIError) as e:
            wait = 2 ** attempt
            print(f"\n  retry {attempt + 1}/{max_attempts} after {wait}s ({type(e).__name__}: {e})")
            time.sleep(wait)
    raise RuntimeError(f"Failed after {max_attempts} attempts")


def estimate_cost(texts: list[str]) -> tuple[int, float]:
    """Rough cost estimate: 1 token ≈ 4 chars for English. Returns (tokens, usd)."""
    total_chars = sum(len(t) for t in texts)
    tokens = total_chars // 4
    usd = tokens / 1_000_000 * config.EMBED_PRICE_PER_1M_TOKENS
    return tokens, usd


def save_cache(embeddings: np.ndarray, ids: list[str], cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / "embeddings.npy", embeddings)
    json.dump(ids, open(cache_dir / "ids.json", "w"))
    print(f"Saved cache: {embeddings.shape} → {cache_dir}")


def load_cached_embeddings(cache_dir: Path) -> tuple[np.ndarray, list[str]]:
    embeddings = np.load(cache_dir / "embeddings.npy")
    ids = json.load(open(cache_dir / "ids.json"))
    return embeddings, ids


def main() -> None:
    """Bootstrap: embed the full 300K corpus pool once."""
    cache_dir = config.EMBED_CACHE_DIR
    if (cache_dir / "embeddings.npy").exists():
        emb, ids = load_cached_embeddings(cache_dir)
        print(f"Cache exists: {emb.shape}, {len(ids)} ids. Skipping.")
        return

    print(f"Loading corpus from {config.CORPUS_CACHE}...")
    data = json.load(open(config.CORPUS_CACHE))
    corpus = data["corpus"]
    print(f"  {len(corpus)} docs")

    texts = [d["text"] for d in corpus]
    ids = [d["id"] for d in corpus]

    tokens, usd = estimate_cost(texts)
    print(f"\nEstimated: ~{tokens:,} tokens, ~${usd:.2f}")
    answer = input("Proceed? [y/N] ").strip().lower()
    if answer != "y":
        print("Aborted.")
        return

    t0 = time.time()
    embeddings = embed_texts(texts)
    dt = time.time() - t0
    print(f"\nDone in {dt:.1f}s ({len(texts) / dt:.0f} passages/sec)")

    save_cache(embeddings, ids, cache_dir)


if __name__ == "__main__":
    main()
