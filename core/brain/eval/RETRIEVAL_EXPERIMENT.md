# Retrieval experiment (issue #71)

Command: `cargo run --release -p nerv-brain --example retrieval_experiment -- <nerv-retrieval-proto dir> [--rerank]`.
Data: the prototype's synthetic corpus (457 messages in scope `alice@tg`; the `bob@tg` messages are not indexed) and its 82 eval queries. Embedder `multilingual-e5-small` via Nerv's `FastembedEmbedder` (fastembed 4.9.1, CPU). Reranker `jina-reranker-v2-base-multilingual` (fastembed `TextRerank`, CPU) over the hybrid top 20. RRF k = 60, 50 candidates per path. Nothing tuned. One run each, 2026-12-05, machine under heavy load (1-min load average 16 to 46 on 16 cores), so latency figures are pessimistic.

Methods: `kw_strict` = Nerv's new FTS5 trigram phrase index (`TrigramIndex`); `vec_noprefix` = what Nerv's embedder does today (no e5 prefixes); `vec_e5prefix` = `query:` / `passage:` prefixes as in the prototype; `hyb_*` = RRF(kw_strict, vec); `+rerank` = cross-encoder reorders the hybrid top 20.

### hit@5

| kind | n | kw_strict | vec_noprefix | vec_e5prefix | hyb_noprefix | hyb_e5prefix | hyb_e5prefix+rerank |
|---|---|---|---|---|---|---|---|
| en_to_zh | 5 | 0.000 | 1.000 | 0.600 | 1.000 | 0.600 | 1.000 |
| exact | 5 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| ja_cross | 5 | 0.000 | 1.000 | 0.800 | 1.000 | 0.800 | 0.800 |
| ja_to_ja | 6 | 0.167 | 0.833 | 0.833 | 0.833 | 0.833 | 0.833 |
| mixed | 6 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| paraphrase | 6 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.667 |
| rare | 16 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| two_char | 6 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.667 |
| xl_only | 22 | 0.000 | 0.409 | 0.364 | 0.409 | 0.364 | 0.545 |
| zh_to_en | 5 | 0.000 | 0.200 | 0.200 | 0.200 | 0.200 | 0.200 |
| ALL | 82 | 0.341 | 0.780 | 0.732 | 0.780 | 0.732 | 0.756 |

### MRR@10

| kind | n | kw_strict | vec_noprefix | vec_e5prefix | hyb_noprefix | hyb_e5prefix | hyb_e5prefix+rerank |
|---|---|---|---|---|---|---|---|
| en_to_zh | 5 | 0.000 | 0.317 | 0.229 | 0.317 | 0.229 | 0.900 |
| exact | 5 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.900 |
| ja_cross | 5 | 0.000 | 0.850 | 0.800 | 0.850 | 0.800 | 0.800 |
| ja_to_ja | 6 | 0.167 | 0.833 | 0.852 | 0.833 | 0.852 | 0.750 |
| mixed | 6 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| paraphrase | 6 | 0.000 | 1.000 | 0.917 | 1.000 | 0.917 | 0.690 |
| rare | 16 | 0.938 | 0.828 | 0.922 | 0.938 | 1.000 | 0.969 |
| two_char | 6 | 1.000 | 0.889 | 0.917 | 1.000 | 1.000 | 0.468 |
| xl_only | 22 | 0.000 | 0.260 | 0.224 | 0.260 | 0.224 | 0.500 |
| zh_to_en | 5 | 0.000 | 0.200 | 0.222 | 0.200 | 0.222 | 0.200 |
| ALL | 82 | 0.329 | 0.648 | 0.647 | 0.678 | 0.668 | 0.707 |

rerank latency per query (top 20, CPU): median 667.6 ms, p95 1221.7 ms

## Reading

- **Port check**: `kw_strict` (0.341 / 0.329) and `vec_e5prefix` (0.732 / 0.647) reproduce the prototype's `RESULTS.md` exactly; `hyb_e5prefix` hit@5 0.732 also matches. Its MRR was 0.668 in this run and 0.662 in an earlier identical run: RRF ties are broken by hash-map order (`rrf_fuse`), so the last digit is not stable.
- **Hybrid vs vector**: same hit@5 in both prefix settings (0.780 = 0.780, 0.732 = 0.732); MRR +0.02 to +0.03, all from `rare` and `two_char`. This repeats the prototype's conclusion: hybrid is not clearly better than vector alone on this corpus.
- **e5 prefixes**: Nerv currently embeds without them. Here no-prefix scored higher hit@5 (0.780 vs 0.732, i.e. 4 of 82 queries: en_to_zh 2, ja_cross 1, xl_only 1) with equal MRR overall. One run, small categories (n = 5); this is not evidence that dropping the prefixes is better in general, only that adding them is not an obvious win to chase.
- **Reranker**: overall hit@5 0.756 and MRR 0.707 vs 0.732 / 0.668 without it, but mixed: big gains on cross-lingual (`en_to_zh` MRR 0.229 to 0.900, `xl_only` hit@5 0.364 to 0.545) and clear losses on `two_char` (hit@5 1.0 to 0.667) and `paraphrase` (1.0 to 0.667). Cost: median 668 ms, p95 1.2 s per query on CPU under load, plus a ~1 GB model. Not enabled in Nerv; worth revisiting only for cross-lingual recall, probably gated on query length.
- Not tested: larger corpora, other embedding models, real (non-synthetic) chat history.
