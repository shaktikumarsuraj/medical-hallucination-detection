# Uncertainty-Aware Biomedical Retrieval-Augmented Generation with Claim Verification and Selective Abstention

## Abstract
Large language models (LLMs) deployed in biomedical question answering risk producing overconfident or unsupported conclusions when relying solely on parametric weights or imperfectly aligned literature. We present an end-to-end, reproducible biomedical Retrieval-Augmented Generation (RAG) framework executed locally on consumer hardware (NVIDIA RTX 4050, 6 GB VRAM) that integrates sparse lexical retrieval (BM25), dense biomedical embeddings (`S-PubMedBert-MS-MARCO`), Reciprocal Rank Fusion (RRF) with cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`), 4-bit instruction generation (`Qwen2.5-3B-Instruct`), claim-level Natural Language Inference (`DeBERTa-v3-base-mnli-fever-anli`), and multi-signal calibrated selective abstention. On held-out `pubmedqa_test` ($n=500$), retrieval grounding increases categorical verdict accuracy by more than $3.6\times$ over parametric generation (`0.1260` to `0.4640`) with `96.0%` inline `[DOC k]` citation compliance. Crucially, fitting an L2-regularized multi-signal risk calibrator strictly on `pubmedqa_cal` ($n=100$) reduces Area Under the Risk-Coverage Curve (AURC) on `pubmedqa_test` from `0.5163` (uncalibrated heuristic) and `0.5574` (NLI-only risk) to `0.4110` (Error AUROC `0.7105`), lifting answered accuracy from `0.4640` at 100% coverage to `0.6029` at 70% coverage. Finally, sentence-level NLI ablation on `scifact_dev` ($n=225$) demonstrates that decomposing abstracts into sentences substantially sharpens entailment (`0.1670` to `0.3051`) and contradiction (`0.2159` to `0.6913`) detection over whole-abstract premises.

---

## 1. Introduction
Biomedical decision support demands both factual grounding in peer-reviewed literature and calibrated abstention when evidence is ambiguous or insufficient. While Retrieval-Augmented Generation (RAG) mitigates parametric knowledge gaps, small quantized LLMs suitable for local clinical or academic deployment still exhibit systematic verdict biases and fluent hallucinations. Rather than forcing a response on every query, selective prediction enables a system to abstain on high-risk outputs. In this work, we design, benchmark, and diagnose a complete local biomedical RAG and selective abstention pipeline across PubMedQA and SciFact under strict anti-leakage controls.

---

## 2. Datasets & Anti-Leakage Protocol
To prevent train/calibration/test contamination and answer leakage, all dataset partitions were grouped by source document identifiers and verified programmatically (`reports/leakage_report.json`):
- **PubMedQA (`pqa_labeled`):** Grouped by `pmid` into `train` ($n=300$), `dev` ($n=100$), `cal` ($n=100$), and held-out `test` ($n=500$). All `long_answer` fields were strictly excluded from both prompts and retrieval corpora.
- **SciFact:** Grouped by cited `doc_id` into `train` ($n=884$) and `dev` ($n=225$) to evaluate cross-task retrieval and scientific claim verification.
- **50k Biomedical Corpus (`corpus_50k.jsonl`):** Constructed from all 6,183 PubMedQA and SciFact evidence abstracts combined with sampled `pqa_artificial` contexts (excluding `long_answer`). HealthVer repository mirrors returned HTTP 404 during acquisition and are recorded as an external data constraint.
- **Leakage Verification:** Automated checks confirmed zero cross-split `pmid` overlaps and zero exact cross-split text overlaps.

---

## 3. System Methodology
1. **Hybrid Retrieval & Cross-Encoder Reranking:** Given a query $q$, top-50 sparse candidates from `BM25Okapi` and top-50 dense cosine candidates from `pritamdeka/S-PubMedBert-MS-MARCO` are merged via Reciprocal Rank Fusion ($\text{RRF}(d) = \sum \frac{1}{60 + r_d}$). The top-20 fused candidates are reranked using `cross-encoder/ms-marco-MiniLM-L-6-v2` to select top-$K$ abstracts ($K=3$ for generation context; $K=10$ for IR evaluation).
2. **Citation-Grounded Generation:** `Qwen/Qwen2.5-3B-Instruct` (4-bit NF4 quantization via `bitsandbytes`, deterministic greedy decoding) generates concise 2-sentence responses citing `[DOC 1]`, `[DOC 2]`, or `[DOC 3]`, terminating with a structured verdict (`yes`, `no`, or `maybe`).
3. **Claim-Level NLI Verification:** Generated responses are stripped of trailing verdict lines and citation tags, segmented into atomic sentences, and paired against their cited `[DOC k]` abstracts in `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` to compute claim-level entailment and contradiction probabilities.
4. **Calibrated Multi-Signal Selective Abstention:** Because raw NLI entailment alone poorly separates categorical verdict errors, we fit an L2-regularized logistic regression risk model ($C=0.25$) strictly on `pubmedqa_cal` ($n=100$) combining NLI entailment/contradiction features, `LLM+RAG` vs. `LLM-alone` verdict agreement, `maybe` verdict indicator, citation presence, lexical hedging markers, and answer length. Queries exceeding a risk threshold are abstained.

---

## 4. Experimental Results

### Table 1: Generation & Grounding Performance Across PubMedQA Splits
| Split ($n$) | LLM-Alone Acc | LLM+RAG Acc | Grounding Gain | Inline `[DOC k]` Citation Rate | Mean NLI Entailment | Mean NLI Contradiction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pubmedqa_cal` (100) | 0.1300 | 0.3700 | +0.2400 | 0.9300 | 0.4155 | 0.0512 |
| `pubmedqa_dev` (100) | 0.1900 | 0.4000 | +0.2100 | 0.9300 | 0.4158 | 0.0615 |
| `pubmedqa_test` (500) | **0.1260** | **0.4640** | **+0.3380** | **0.9600** | 0.4119 | 0.0476 |

### Table 2: Selective Abstention & Risk-Coverage Evaluation on `pubmedqa_test` ($n=500$)
| Risk Scoring Method | AURC (Lower = Better) | Error AUROC (Higher = Better) | Acc @ 100% Cov | Acc @ 90% Cov | Acc @ 80% Cov | Acc @ 70% Cov | Acc @ 60% Cov |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Ordering Baseline | 0.5092 | 0.5265 | 0.4640 | 0.4689 | 0.4675 | 0.4686 | 0.4700 |
| NLI-Only Risk ($1 - p_{\text{ent}} + p_{\text{con}}$) | 0.5574 | 0.4430 | 0.4640 | 0.4600 | 0.4425 | 0.4286 | 0.4067 |
| Uncalibrated Heuristic Risk | 0.5163 | 0.4606 | 0.4640 | 0.4578 | 0.4425 | 0.4257 | 0.4133 |
| **Calibrated Multi-Signal Risk (Fit on `cal`)** | **0.4110** | **0.7105** | **0.4640** | **0.5133** | **0.5575** | **0.6029** | **0.5933** |

### Table 3: External Retrieval & Sentence-Level NLI Ablation on `scifact_dev` ($n=225$)
| Retrieval Metric | Score | NLI Premise Granularity | Mean Max Entailment | Mean Max Contradiction |
| :--- | :---: | :--- | :---: | :---: |
| Recall@5 | 0.6756 | Whole-Abstract Top-1 Premise | 0.1670 | 0.2159 |
| Recall@10 | 0.7600 | Sentence-Level Top-1 Abstract | 0.2309 | 0.4776 |
| MRR@10 | 0.5413 | Sentence-Level Top-3 Abstracts | 0.3051 | 0.6913 |
| nDCG@10 | 0.5893 | **Sentence-Level Top-3 (Gold Hit, 58.2%)** | **0.3404** | **0.7095** |

### Table 4: Prompt Sensitivity Ablation (`v1` vs. Contrastive Prompt `v2`)
| Prompt Variant | `dev` Acc ($n=100$) | `cal` Acc ($n=100$) | `dev` Pred Dist (`yes / no / maybe`) | Observation |
| :--- | :---: | :---: | :---: | :--- |
| **v1 (Concise 2-Sentence + Verdict)** | **0.4000** | **0.3700** | Balanced (`yes`-leaning) | Selected primary generator configuration |
| v2 (Contrastive Rules + Logit Probe) | 0.2800 | 0.2200 | `16 / 11 / 73` | Explicit `'maybe'` rules caused `'maybe'` over-prediction (`73%` dev / `69%` cal) |

---

## 5. Error Analysis & Key Insights
1. **Why Single-Signal NLI Underperforms in Selective Prediction:** NLI-only risk (`AURC = 0.5574`) degrades accuracy at lower coverage because `Qwen2.5-3B-Instruct` often produces grammatically entailed summaries of an abstract while selecting an incorrect final categorical label.
2. **Failure Mode 1 — Over-Prediction of `maybe`:** On `pubmedqa_test`, the generator predicted `maybe` 133 times with only `0.1128` precision (vs. 44 gold `maybe` instances). Consequently, `is_maybe` (learned weight `+0.7579`) and lexical hedging (`+0.2178`) served as the strongest error predictors in the calibrated risk model.
3. **Failure Mode 2 — Asymmetric Affirmative (`yes`) Bias:** Gold `yes` instances achieved `0.7040` accuracy (195/277), whereas gold `no` instances achieved only `0.1229` (22/179) due to strong affirmative prior bias (`326` predicted `yes` vs. `41` predicted `no`).
4. **Premise Granularity in Scientific Verification:** Evaluating SciFact claims against individual abstract sentences rather than full abstracts eliminates premise dilution, doubling detected entailment (`0.1670` to `0.3051`) and more than tripling contradiction sensitivity (`0.2159` to `0.6913`).

---

## 6. Conclusion & Future Work
We demonstrated that a consumer-GPU biomedical RAG pipeline combining hybrid retrieval, claim-level NLI, and multi-signal risk calibration substantially improves both grounded accuracy (`+33.8` points over parametric generation) and selective reliability (`+13.89` points answered accuracy gain at 70% coverage). Future extensions include distribution-free conformal risk control, class-balanced preference tuning to mitigate affirmative bias, and multi-hop evidence aggregation across unindexed biomedical corpora.
