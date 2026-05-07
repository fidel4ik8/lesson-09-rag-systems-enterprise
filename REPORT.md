# ЗВІТ — Find the Breaking Point

## Налаштування

- **Датасет:** MS MARCO Passage Ranking (BeIR), 100 валідаційних запитів з ground-truth qrels.
- **Embeddings:** OpenAI `text-embedding-3-small` (1536-вимірні, $0.02 за 1M токенів).
- **Baseline-ретрівер:** numpy brute-force cosine по L2-нормалізованих embeddings.
- **Розміри:** 1K → 10K → 100K → 300K passages. Subsets відтворювані через фіксований seed; кожен subset завжди містить усі 107 relevant docs.
- **Eval:** recall@1, recall@5, recall@10, MRR@10, latency p50/p95/p99 (на запит).

## Що ми виміряли — точка перелому

Dense baseline показує два чіткі переломи:

| size | recall@1 | recall@10 | latency p50 |
|---|---|---|---|
| 1K | 0.99 | 1.00 | 0.04 ms |
| 10K | 0.95 | 1.00 | 0.66 ms |
| 100K | **0.80** | 0.97 | 7.6 ms |
| 300K | **0.73** | 0.94 | 20.3 ms |

- **Recall@1 ламається між 10K і 100K**: −16% за один крок (0.95 → 0.80), потім ще −9% до 300K. Сумарно **−26%** проти 1K.
- **Recall@10 майже не падає** (−6% на всьому діапазоні): релевантний документ не зникає з топ-10, він лише сповзає нижче позиції 1.
- **Latency лінійна по N** — майже ідеальна пряма у log-log (slope ≈ 1), як і має бути для `O(N)` brute-force matmul. На 1M це означало б ~70 ms p50, що впритул до типового SLA в 100 ms.

Це **частково підтверджує** гіпотезу (recall@1 деградує швидше за recall@10; latency лінійна). Частина "hybrid виправляє recall@1" була перевірена нижче і **не підтвердилась**.

## Спроби fix'у та результати (всі на 300K)

| Ретрівер | recall@1 | recall@10 | latency p50 |
|---|---|---|---|
| **dense (baseline)** | **0.73** | 0.94 | **20 ms** |
| bm25 alone (наївна токенізація) | 0.53 | 0.73 | 228 ms |
| hybrid RRF (1:1) | 0.65 | 0.90 | 255 ms |
| hybrid RRF weighted (2:1) | 0.68 | 0.94 | 251 ms |
| rerank — BM25 над dense top-200 (1:1) | 0.66 | 0.93 | 342 ms |
| rerank — BM25 над dense top-200 (4:1) | 0.71 | **0.96** | 267 ms |

**Кожен BM25-fusion програв dense на recall@1.** Найближчий варіант (`rerank_weighted` 4:1) лише наблизився до dense на −2pp, але був у 13 разів повільніший. Єдине світле місце: `rerank_weighted` підняв recall@10 з 0.94 → 0.96 на 300K — BM25 витяг кілька релевантних docs, які dense взагалі не повернув у топ-10.

## Чому гіпотеза не підтвердилась тут

1. **BM25 з наївною токенізацією — слабкий на MS MARCO.** Наш токенізатор — `[a-z0-9]+` з lowercase, без видалення stop-words, без стеммінгу. MS MARCO queries короткі ("how many years did william bradford serve…") і складаються здебільшого з низькоінформативних слів; без фільтрації BM25 не може через IDF виокремити дискримінативні терміни.
2. **OpenAI dense embeddings достатньо сильні, щоб будь-яка fusion додала більше шуму, ніж сигналу.** Навіть коли BM25 обмежений до top-200 кандидатів від dense, RRF з рівними вагами дає шумному лексичному сигналу достатньо влади, щоб перевернути правильний dense-топ-1. Важка вага (4:1) пом'якшує це, але не дає чистого виграшу на recall@1, бо "помилки" BM25 корельовані, а не випадкові.
3. **Latency-ціна посилює проблему.** `rank_bm25` — чистий Python; на 300K документів кожен запит займає ~250 ms проти 20 ms на векторизованому dense matmul. Тож навіть якби recall у hybrid був на рівні — компроміс по latency важко виправдати.

## Рекомендації для production на 1M+

- Для покращення **recall** правильний інструмент — **cross-encoder reranker** (наприклад, `BAAI/bge-reranker-v2-m3` поверх dense top-50). Література (і сам README) кажуть, що це дає +10–20% recall на MS MARCO — набагато більше, ніж +2–5% від hybrid навіть коли hybrid працює.
- Якщо hybrid обов'язковий з міркувань бюджету — **інвестуйте у нормальний sparse pipeline**: видалення stop-words, Porter stemming, або краще — перехід на learned sparse (SPLADE), який домінує BM25 на BEIR.
- Для **latency** замініть numpy brute-force на **HNSW** (FAISS чи Qdrant). Brute-force на 1M — це ~70 ms p50; HNSW зазвичай дає ~1 ms з втратою recall на 1–2pp. Це ортогонально до проблеми recall@1 і вирішує лінійне scaling.
- **Квантизуйте embeddings** (int8 чи binary) починаючи з 5M docs, щоб тримати RAM під 10 GB; втрати якості з OpenAI embeddings малі.

## Що змінили в шаблоні

`homework/template/data_loader.py` і `metrics.py` використані як є. Виправляти баги в шаблоні не довелось; єдиний практичний нюанс — використано `DISTRACTOR_TARGET = 300_000`, що дає в кешованому пулі 107 relevant + 300_000 distractors — рівно стільки, скільки потрібно для нашого найбільшого розміру.

## Артефакти

- `results/metrics.csv` — 24 рядки (4 розміри × 6 ретріверів).
- `results/scaling_recall.png` — scaling-лінії для метрик recall (тільки dense).
- `results/scaling_latency.png` — log-log latency, видно лінійність `O(N)` brute-force.
- `results/all_retrievers_300k.png` — bar chart порівняння всіх ретріверів на 300K.
- `results/recall1_all.png` — recall@1 лінії для кожного ретрівера vs size.
