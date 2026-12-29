# Trellis quantisation for MiniLM

**Yihao WANG**

This entry encodes three coordinates in two bits. Each 384-dimensional MiniLM vector occupies exactly 32 bytes in the search index. A separate full-precision document store supports the same top-100 reranking depth as the binary reranking baseline.

## Measurements

| BitBudget evaluation | Corpora | Trellis nDCG@10 | Binary + rerank | Float32 | Relative nDCG@10 |
|---|---:|---:|---:|---:|---:|
| [Release](published/card_minilm.json) | 3 | 0.444 | 0.443 | 0.444 | 99.9 ± 0.1% |
| [Current](current/card_minilm.json) | 3 | 0.488 | 0.487 | 0.489 | 99.8 ± 0.1% |
| [Release](published-four/card_minilm.json) | 4 | 0.425 | 0.423 | 0.425 | 99.9 ± 0.1% |
| [Current](current-four/card_minilm.json) | 4 | 0.458 | 0.457 | 0.459 | 99.9 ± 0.1% |

The live table uses the three corpora SciFact, NFCorpus and ArguAna. The Markdown table also includes FiQA. The release rows use BitBudget 0.3.1 to match the published MiniLM cards. On the [current revision](https://github.com/sjmoran/bitbudget/commit/8f98f20fe5455b563d715ee70ddbd20fafd6fe71), ArguAna scoring [excludes query self-matches](https://github.com/sjmoran/bitbudget/commit/9428540). The corresponding cards keep that change separate. Baseline values shown here were rerun on the same embeddings as the new method. Small differences from published numbers can arise from the numerical environment and tied scores. The original table entries are unchanged.

## Storage and retrieval

The encoder uses a Viterbi search over 64 states to minimise squared reconstruction error. Each bit changes the state. A fixed table maps alternating states to one or two values from a symmetric eight-level scalar quantiser. The starting state is always zero. The table is generated from constants in the source. Encoding uses no relevance labels, corpus-specific training or tuned test parameters.

The decoder needs the packed bytes and the model dimension. The dimensions are fixed for the complete index. There are no stored per-vector scales, norms, residuals, pointers or learned dictionaries. The packed form was written to disk and decoded in a fresh process. [Byte totals and digests](packed_sizes.json) cover each corpus.

The query remains in floating point. Approximate scores select at most 100 candidates, then the method reads those original vectors for exact scoring. The index is lossy. A full 384-dimensional float32 vector occupies 1,536 bytes. Keeping all original vectors alongside the index requires 1,568 bytes per document before shared identifiers and storage overhead. Decoded vectors, scores and the temporary search buffer are working memory. The site's quality flag means at least 99.5% retained nDCG under its existing display convention.

## Reproduce

Use [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) and the standard [BEIR datasets](https://github.com/beir-cellar/beir). These runs used Python 3.14, NumPy 2.4.6, PyTorch 2.13.0 on CPU, sentence-transformers 5.2.3 and transformers 4.57.6. The model ran with the built-in limit of 256 tokens, batch size 64 and unit normalisation. No corpus text, model weights or document vectors are included.

After installing this change with the embedding dependencies, run the two evaluations into separate output directories.

```sh
bitbudget run --embedder minilm --corpus scifact nfcorpus arguana --methods yihao-tcq2of3+rerank binary+rerank float32 --out results/three
bitbudget run --embedder minilm --corpus scifact nfcorpus arguana fiqa --methods yihao-tcq2of3+rerank binary+rerank float32 --out results/four
```

For the release comparison, install BitBudget 0.3.1 separately and add the same [method module](../../src/bitbudget/yihao_trellis.py) and its registration import from [the package initializer](../../src/bitbudget/__init__.py). Run the same commands or use `bitbudget eval` with embeddings from `bitbudget embed`.
