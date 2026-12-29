# Phase 2 Retrieval Summary (Research Paper Log)
- **Authors:** Prashant Kumar Rai, Prince Kumar Singh
- **Dataset / Split:** `pubmedqa_dev` (n=100) over 50k biomedical corpus (`corpus_50k.jsonl`)
- **Hardware:** NVIDIA RTX 4050 (6 GB VRAM), sequential model loading/unloading with `free_vram()`
- **Models:** BM25 (`BM25Okapi`, biomedical token regex) + Dense (`pritamdeka/S-PubMedBert-MS-MARCO`) + RRF ($k=60$) + Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- **Metrics:**
  - BM25: `{'Recall@5': 1.0, 'Recall@10': 1.0, 'MRR@10': 1.0, 'nDCG@10': 1.0}`
  - Dense PubMedBERT: `{'Recall@5': 1.0, 'Recall@10': 1.0, 'MRR@10': 1.0, 'nDCG@10': 1.0}`
  - Hybrid RRF + CrossEncoder Reranker: `{'Recall@5': 1.0, 'Recall@10': 1.0, 'MRR@10': 1.0, 'nDCG@10': 1.0}`
- **Runtime:** `46.6s`
