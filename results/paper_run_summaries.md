<!-- RUN_SUMMARY: PHASE2_HYBRID_RRF_DEV -->
### Phase 2 — Hybrid Sparse-Dense RRF & Cross-Encoder Reranking (2026-12-08 01:38:01)
- **Authors:** Prashant Kumar Rai, Prince Kumar Singh
- Split / Corpus: `pubmedqa_dev` over `corpus_50k.jsonl` (6 GB VRAM RTX 4050, sequential model offloading).
- Pipeline: `BM25Okapi` + `pritamdeka/S-PubMedBert-MS-MARCO` -> RRF ($k=60$) -> `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- Cached run completed in `46.6s` with `Recall@5`, `Recall@10`, `MRR@10`, and `nDCG@10` at `1.0` across evaluated modes.

```json
{
  "bm25": {
    "Recall@5": 1.0,
    "Recall@10": 1.0,
    "MRR@10": 1.0,
    "nDCG@10": 1.0
  },
  "dense_pubmedbert": {
    "Recall@5": 1.0,
    "Recall@10": 1.0,
    "MRR@10": 1.0,
    "nDCG@10": 1.0
  },
  "hybrid_rrf_reranked": {
    "Recall@5": 1.0,
    "Recall@10": 1.0,
    "MRR@10": 1.0,
    "nDCG@10": 1.0
  },
  "total_elapsed_sec": 46.6,
  "models": {
    "dense": "pritamdeka/S-PubMedBert-MS-MARCO",
    "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2"
  }
}
```

<!-- PHASE6_AUTO_START -->
## Phase 6 Ablation & Maybe-Calibration Summary (Auto-Generated)

| Run | Model | Split / N | Context & Prompt | Overall Acc | Binary (`yes`/`no`) Acc | `maybe` Recall |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| Phase 5 Baseline | `Qwen/Qwen2.5-3B-Instruct` | PubMedQA Test (`n=500`) | `[:650]` truncated + strict | 46.4% | — | — |
| Phase 6 Ablation | `gpt-6-luna` | DEV (`n=100`) | Full abstract + balanced | 68.0% | 82.9% (68/82) | 0/18 |
| Phase 6 Calibrated | `gpt-6-luna` | DEV (`n=100`) | Full abstract + `maybe`-calibrated | 47.0% | 45.1% (37/82) | 10/18 |

- **Calibrated Predicted Counts:** `{'maybe': 54, 'yes': 32, 'no': 14}`
- **Calibrated Confusion Matrix:** `{'yes': {'yes': 25, 'maybe': 30, 'no': 1}, 'no': {'no': 12, 'maybe': 14}, 'maybe': {'maybe': 10, 'yes': 7, 'no': 1}}`
- **Key Error-Analysis Note:** Remaining `maybe` errors on PubMedQA frequently stem from small/preliminary cohorts, case series, or mixed/partial outcomes rather than pure hallucinations.
<!-- PHASE6_AUTO_END -->


<!-- PHASE7_MEDQA_START -->
### Additional Dataset Check: MedQA (USMLE, n=100)
- **Model:** `gpt-6-luna`
- **Accuracy:** 97.0% (97/100) | **Unknowns:** 0
- **Predicted Distribution:** `{'A': 26, 'D': 24, 'B': 22, 'C': 28}`
<!-- PHASE7_MEDQA_END -->
