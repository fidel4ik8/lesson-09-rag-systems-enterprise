# Lesson 9 ДЗ — Find the Breaking Point

Експеримент по scaling RAG retrieval на MS MARCO: dense brute-force baseline проти
кількох hybrid-варіантів (BM25 + dense + RRF) на 1K → 300K passages. Висновки —
у [REPORT.md](REPORT.md).

## Стек

- **Embeddings:** OpenAI `text-embedding-3-small` (1536-вимірні).
- **Baseline-ретрівер:** numpy brute-force cosine.
- **Спроби fix:** BM25 наодинці, hybrid RRF (1:1 і 2:1), BM25 reranker над dense top-200 (1:1 і 4:1).
- **Eval:** recall@1/5/10, MRR@10, latency p50/p95/p99 (без LLM, лише звірка doc-id з qrels).

## Структура файлів

| Файл | Призначення |
|---|---|
| `config.py` | Константи (sizes, top-K, batch, ваги, шляхи). |
| `embed.py` | Batched OpenAI embeddings з retry і кешем на диск. |
| `retriever.py` | `DenseRetriever`, `BM25Retriever`, `HybridRetriever` (RRF), `HybridRerankRetriever`. |
| `experiment.py` | Scaling loop. CLI: `--retrievers dense,bm25,hybrid,hybrid_weighted,rerank,rerank_weighted` і `--sizes`. Дописує/мерджить у `results/metrics.csv`. |
| `plots.py` | Генерує 4 PNG-графіки в `results/`. |
| `cache/` | `embeddings.npy` (1.7 GB) + `ids.json`. У `.gitignore`. |
| `results/` | `metrics.csv` і PNG-и. |

## Як запустити

```bash
cd my_homework
python3.12 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip && pip install -r requirements.txt
cp .env.example .env  # потім впишіть туди свій OPENAI_API_KEY

# 1. Один раз: streaming MS MARCO у homework/template/cache/corpus.json (~5-10 хв)
python ../homework/template/data_loader.py

# 2. Один раз: embedding повного пулу (~$0.50, ~10-15 хв)
python embed.py

# 3. Прогон усіх ретріверів на всіх розмірах
python experiment.py --retrievers dense,bm25,hybrid,hybrid_weighted,rerank,rerank_weighted

# 4. Графіки
python plots.py
```

## Headline-результат (300K)

| Ретрівер | recall@1 | recall@10 | p50 latency |
|---|---|---|---|
| dense (baseline) | **0.73** | 0.94 | **20 ms** |
| bm25 | 0.53 | 0.73 | 228 ms |
| hybrid (1:1 RRF) | 0.65 | 0.90 | 255 ms |
| hybrid_weighted (2:1) | 0.68 | 0.94 | 251 ms |
| rerank (1:1, dense top-200) | 0.66 | 0.93 | 342 ms |
| rerank_weighted (4:1) | 0.71 | **0.96** | 267 ms |

Чистий dense виграє на recall@1 на кожному масштабі. Гіпотеза з README ("hybrid
виправляє деградацію recall@1") на цьому setup'і **спростована** — деталі в REPORT.md.
