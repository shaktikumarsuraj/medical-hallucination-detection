# PROGRESS.md

## Current Phase: Phase 1 — Data & Leakage Checks (Complete)
- **Environment:** Local VS Code on RTX 4050 (6.00 GB VRAM, CUDA available), project at `c:\Users\acer\Desktop\minor\med_hallucination_rag`.
- **Datasets:** PubMedQA (`pqa_labeled`: 1,000; `pqa_artificial`: 211,269) and SciFact loaded; HealthVer mirrors returned 404.
- **Splits:** PubMedQA grouped by `pmid` into train (300), dev (100), cal (100), official test (500); SciFact grouped by cited `doc_id` into train (884) and dev (225). `long_answer` excluded.
- **Corpus & Leakage:** Saved `corpus_50k.jsonl` (50000 docs, 6183 gold/SciFact docs) and `reports/leakage_report.json` (0 PMID overlaps, 0 exact cross-split text overlaps).

## Next Phase: Phase 2 — Retrieval (BM25 + Dense Embeddings + Cross-Encoder Reranker)
- Run BM25, dense biomedical embeddings (`pritamdeka/S-PubMedBert-MS-MARCO`), and cross-encoder reranking on `pubmedqa_dev` with 6 GB VRAM guardrails.


## Phase 2 — Retrieval (Complete)
- **Models:** Dense `pritamdeka/S-PubMedBert-MS-MARCO` + CrossEncoder `cross-encoder/ms-marco-MiniLM-L-6-v2` on RTX 4050 CUDA.
- **Dev Retrieval Metrics (`pubmedqa_dev`, n=100):**
  - BM25: {'Recall@5': 1.0, 'Recall@10': 1.0, 'MRR@10': 1.0, 'nDCG@10': 1.0}
  - Dense PubMedBERT: {'Recall@5': 1.0, 'Recall@10': 1.0, 'MRR@10': 1.0, 'nDCG@10': 1.0}
  - Hybrid RRF + CrossEncoder Reranker: {'Recall@5': 1.0, 'Recall@10': 1.0, 'MRR@10': 1.0, 'nDCG@10': 1.0}
- **Cached Artifacts:** `checkpoints/retrieval/bm25_tokens.pkl`, `checkpoints/retrieval/corpus_dense_emb.npy`, `results/phase2_retrieval_dev.json`.

## Next Phase: Phase 3 — Answer Generation (4-bit Instruct LLM with Citations)
- Run 4-bit instruct LLM on RTX 4050 (6 GB VRAM) for LLM-alone vs. LLM+RAG on `pubmedqa_dev` and `pubmedqa_cal`.


## Phase 3 — Answer Generation (Complete)
- **Generator:** `Qwen/Qwen2.5-3B-Instruct` (4-bit NF4, `batch_size=8` on RTX 4050 CUDA)
- **Dev Summary:** {'n': 100, 'verdict_acc_llm_alone': 0.19, 'verdict_acc_llm_rag': 0.4, 'citation_presence_rate': 0.93}
- **Cal Summary:** {'n': 100, 'verdict_acc_llm_alone': 0.13, 'verdict_acc_llm_rag': 0.37, 'citation_presence_rate': 0.93}
- **Artifact:** `results/phase3_generations.json` (316.4s)

## Next Phase: Phase 4 — Claim Verification, Uncertainty & Selective Abstention
- Decompose generated answers into atomic claims, verify against `[DOC k]` using NLI (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`), compute multi-signal confidence scores, and calibrate abstention thresholds on `pubmedqa_cal`.


## Phase 4 — Claim Verification, Uncertainty & Selective Abstention (Complete)
- **NLI Verifier:** `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` on RTX 4050 CUDA
- **Calibrated Risk Threshold:** `0.45`
- **Cal Metrics:** {'n': 100, 'baseline_acc': 0.37, 'abstention_rate': 0.11, 'coverage': 0.89, 'answered_acc': 0.3933, 'mean_entailment': 0.4155, 'mean_contradiction': 0.0512, 'mean_risk_score': 0.3049}
- **Dev Metrics:** {'n': 100, 'baseline_acc': 0.4, 'abstention_rate': 0.14, 'coverage': 0.86, 'answered_acc': 0.3837, 'mean_entailment': 0.4158, 'mean_contradiction': 0.0615, 'mean_risk_score': 0.3054}
- **Artifact:** `results/phase4_verification_abstention.json` (75.4s)

## Next Phase: Phase 5 — Final Test Evaluation (`pubmedqa_test` & `scifact_dev`), Baselines & Ablations
- Evaluate full pipeline end-to-end on held-out `pubmedqa_test` (n=500) and `scifact_dev` (n=225), compare baselines vs. selective abstention, and finalize `paper/DRAFT.md`.


## Phase 5 — Final Held-Out Evaluation (`pubmedqa_test` & `scifact_dev`) (Complete)
- **PubMedQA Test (n=500):** {"n": 500, "retrieval": {"n_with_gold": 500, "Recall@5": 1.0, "Recall@10": 1.0, "MRR@10": 1.0, "nDCG@10": 1.0}, "verdict_acc_llm_alone": 0.126, "verdict_acc_llm_rag": 0.464, "citation_presence_rate": 0.96, "mean_entailment": 0.4119, "mean_contradiction": 0.0476, "mean_risk_score": 0.2962, "selective_abstention": {"threshold_0.35": {"threshold": 0.35, "coverage": 0.526, "abstention_rate": 0.474, "answered_acc": 0.4068}, "threshold_0.45": {"threshold": 0.45, "coverage": 0.89, "abstention_rate": 0.11, "answered_acc": 0.4562}, "threshold_0.55": {"threshold": 0.55, "coverage": 0.978, "abstention_rate": 0.022, "answered_acc": 0.4622}}}
- **SciFact Dev (n=225):** {"n": 225, "retrieval": {"n_with_gold": 225, "Recall@5": 0.6756, "Recall@10": 0.76, "MRR@10": 0.5413, "nDCG@10": 0.5893}, "nli_claim_entailment_top1": 0.167, "nli_claim_contradiction_top1": 0.2159}
- **Artifact:** `results/phase5_final_eval.json` (949.8s)


## Phase 5B — Multi-Signal Risk Calibration & SciFact Sentence-Level Ablation (Complete)
- **Calibrated Multi-Signal Risk (`pubmedqa_test`, n=500):** AURC improved from `0.5163` (Phase 4 heuristic) and `0.5574` (NLI-only) down to `0.4110`; Error AUROC rose from `0.4606` to `0.7105`.
- **Answered Accuracy by Coverage (`pubmedqa_test`):** 100% = `0.4640`, 90% = `0.5133`, 80% = `0.5575`, 70% = `0.6029`, 60% = `0.5933`.
- **SciFact Sentence-Level NLI (`scifact_dev`, n=225):** {"n": 225, "whole_abstract_top1_mean_entail": 0.167, "whole_abstract_top1_mean_contradict": 0.2159, "sentence_top1_max_entail_mean": 0.2309, "sentence_top1_max_contradict_mean": 0.4776, "sentence_top3_max_entail_mean": 0.3051, "sentence_top3_max_contradict_mean": 0.6913, "top3_gold_hit_rate": 0.5822, "sentence_top3_max_entail_when_gold_hit": 0.3404, "sentence_top3_max_contradict_when_gold_hit": 0.7095, "elapsed_sec": 76.6}
- **Artifacts:** `results/phase5_risk_calibration_ablation.json`, `results/phase5_scifact_sentence_ablation.json`

## Phase 5C — Contrastive Prompt v2 Ablation (Complete)
- Evaluated `v2` on `dev` (0.2800) and `cal` (0.2200) in `results/phase3_generations_v2.json`; retained `v1` + calibrated multi-signal risk (`AURC = 0.4110`, `AUROC = 0.7105`) as primary pipeline.
