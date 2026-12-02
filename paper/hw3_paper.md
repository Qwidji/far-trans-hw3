---
title: "Does the Candidate Pool Limit an LLM Reranker? A Development Study on FAR-Trans"
---

**Author:** Bui Duc Trung · **Team:** none (individual work, no registered project team) · **Repository:** github.com/Qwidji/far-trans-hw3 · **Experiment commit:** `339e35a`
**Course:** LLM4Rec (GSB), Homework 3 — *development results, not official benchmark scores.*

## Abstract

We study an LLM used as a **Ranker** for financial asset recommendation on FAR-Trans. The course LLMRank
adaptation reorders 50 content-based (CBF) candidates; on the 100-user development sample it ties its
initial order (nDCG@10 0.0201) and CBF is the weakest classical baseline. We ask whether the reranker is
limited by its *candidate pool*. Holding the model (Qwen3-1.7B, greedy), prompt, users, cutoff and labels
fixed, we replace the CBF pool with a **recency pool** (all past Buy-or-Sell assets by latest date, then CBF
fill). The recency pool contains 13 of the 18 future-purchase items versus 6 for CBF, raising the oracle
reordering ceiling from 0.0492 to 0.0661. On the recency pool the LLM reranker reaches nDCG@10 0.0269 versus
0.0240 for the same pool's initial order (4 of 11 labelled users improve, 7 unchanged, none worse; 10/100
invalid outputs fall back), but it remains below Popularity (0.0286) and Latest buy (0.0277). A shuffle ablation that changes only the presentation
order of the same candidates drops the LLM to 0.0178 — below the unchanged initial order — so its gain depends
on being shown candidates in recency order rather than on reasoning over the dated history it also receives.
With 11 labelled users, all differences are small and uncertain.

## 1 Introduction

LLM rerankers can only reorder what retrieval gives them. FAR-Trans purchases are strongly repetitive:
the course README shows recency baselines are the strongest classical methods on larger cohorts, yet the
provided LLM Ranker receives CBF candidates. **Research question:** *For a zero-shot LLM reranker on FAR-Trans,
does replacing CBF candidates with recency-based candidates change nDCG@10 relative to each pool's own
initial order, and how much of the LLM's ranking follows the presentation order rather than the user's
history?* Intervention: candidate pool (CBF → recency). Comparators: each pool's initial order (matched
control), the four classical baselines, and the provided LLMRank. Outcome: nDCG@10. Population: the
deterministic 100-user warm development sample.

**LLM role.** The LLM is used only as a **Ranker**: it receives the user's as-of profile, Buy counts, the 15
most recent dated Buys and 50 fixed candidates, and returns 10 candidate ISINs. It cannot add assets, so any
change versus the matched control is attributable to reordering; the pool change is attributable to retrieval.

## 2 Related Work

Hou et al. (ECIR 2024) show LLMs act as zero-shot rankers but are sensitive to the order in which candidates
are presented (position bias) and benefit from recency-aware prompting; the course LLMRank adapts this
sequential prompt without bootstrapping or permutation aggregation. Retrieve-then-rerank pipelines are bounded
by first-stage recall, which motivates our pool intervention. FAR-Trans (Sanz-Cruzado et al., 2024) provides
the customer, asset, price and transaction data used here.

## 3 Method

**Data and protocol (frozen, unchanged starter).** Cutoff 2021-06-01 (exclusive); labels are Buy rows in
the next 30 days intersected with the 767 eligible assets; repeat purchases allowed; reconstructed initial
positions (38,019 rows) excluded; users are the starter's deterministic warm sample (seed-42 SHA-256 order,
never selected on future data). `protocol_hash` = `50efd4aeb415…` (full value in `outputs/baseline/protocol.json`).

**Pools.** *CBF pool:* the starter's top-50 CBF candidates. *Recency pool (our change):* every eligible asset
the user bought or sold before the cutoff, ordered by latest event date (ISIN tie-break), then filled from the
user's CBF order to 50 items. Only dates are used; no future row, label or price enters either pool.

**Ranker.** The course `ranker.py` is reused unchanged (prompt, parser, validation, fallback). On invalid
output (wrong count, duplicates, outside-pool ID, no JSON) the user receives the pool's initial top-10
(`--on-invalid fallback`); invalid counts and parse repairs are reported. Model `Qwen/Qwen3-1.7B`, revision
`70d244cc…`, greedy, thinking off, 8192-token context, 512 new tokens. Our only code additions
(`hw3/run_ranker.py`) are the recency pool and an Apple-silicon generator (the course runtime supports CUDA/CPU
only). The pinned weights were converted locally to MLX in bfloat16 (no quantisation) and run with `mlx_lm`
using the same chat template and greedy decoding.

**Ablation.** Run C repeats B with `--shuffle-seed 42`: identical candidate *set* and control, but the
candidates are presented to the LLM in a hash-shuffled order. If B ≫ C, the LLM mostly copies the recency
order it was shown; if B ≈ C, it uses the history itself.

## 4 Experiments

**Hardware/software.** Apple M1, 8 GB unified memory, macOS (Darwin 25.1), Python 3.13, mlx-lm (bfloat16);
the course pins torch 2.11.0 / transformers 4.57.6. Classical baselines: pure-Python starter, 3.8 s wall,
0.61 GB peak RSS. A first attempt with transformers on the MPS backend took ~170 s per user and 2 of the first
3 users failed with `MPS backend out of memory` (~5,100-token prompts). Because the course ranker would have
counted these as invalid outputs and silently fallen back, we stopped that run (kept in
`outputs/FAILED_B_mps_oom/`) instead of reporting it. Sanity check: for the one user that completed under MPS,
the MLX output is token-for-token identical.

**Table 1 — Development results (100 users; 11 with future purchases; empty truth = 0).**

| Method | nDCG@10 all users | nDCG@10 nonempty (n=11) | Invalid / fallback |
|---|---:|---:|---:|
| Popularity | 0.0286 | 0.2599 | – |
| CBF | 0.0201 | 0.1827 | – |
| Latest buy | 0.0277 | 0.2520 | – |
| Latest buy or sell | 0.0271 | 0.2464 | – |
| CBF pool, initial order (control A) | 0.0201 | 0.1827 | – |
| A: LLMRank on CBF pool (course, *reported*, RTX 5070 Ti) | 0.0201 | 0.1827 | 22/100 |
| Recency pool, initial order (control B/C) | 0.0240 | 0.2177 | – |
| **B: LLMRank on recency pool (ours)** | **0.0269** | **0.2448** | 10/100 |
| C: B with shuffled presentation (ablation) | 0.0178 | 0.1614 | 8/100 |

**Table 2 — Pool diagnostics (post-hoc; truth used only for analysis).** 18 future-purchase items over 11 users.

| Pool | Truth items in pool | in initial top-10 | Users with ≥1 hit in pool | Oracle nDCG@10 (all) |
|---|---:|---:|---:|---:|
| CBF | 6 | 5 | 6 | 0.0492 |
| Recency | 13 | 8 | 7 | 0.0661 |

The oracle is the best nDCG@10 reachable by *reordering* the pool; it bounds what any reranker can achieve.

**Runtime.** Data preparation 3.7 s and model loading 4.0 s per run, reported separately from recommendation
generation. Run B: 1,942 s wall for 100 users (95 new model calls, mean 20.4 s, mean prompt 5,195 tokens; 5 calls
were cache hits because two groups of users — 2 and 5 users — have byte-identical prompts, i.e. identical
history and profile). Run C: 1,970 s wall (95 new calls, mean 20.7 s). No training was performed.

**Personal verification (hand-worked).** For user `870E…5600`, Latest buy, I filtered raw `transactions.csv`
with `awk` independently of the starter. Future Buys: GRS014003032 (twice) and GRS191213008 → truth set of 2.
Their last pre-cutoff Buy dates put them at ranks 1 and 4 of the recency list (ranks 1–5 match the raw dates
exactly). nDCG@10 = (1 + 1/log₂5)/(1 + 1/log₂3) = 1.4307/1.6309 = **0.8772**, equal to the starter's
0.8772153. I also confirmed that all four baseline numbers reproduce the course README to four decimals and
that the course unit tests pass (58 starter, 26 LLM).

## 5 Discussion

**What changed.** Moving from the CBF pool to the recency pool helps mainly through *retrieval*: the pool's own
initial order already rises from 0.0201 to 0.0240, and the LLM adds a further +0.0029 (0.0240 → 0.0269). The gain
comes from four labelled users whose purchased asset the LLM moved up (per-user Δ +0.055 to +0.097); for the other
seven the score is unchanged, because the purchased asset is either outside the pool (4 users have no hit in it)
or already at the same rank. No labelled user got worse. On the 90 valid outputs the mean is 0.0202 vs 0.0169 for
the control. The LLM still does not beat simple recency or popularity on this sample.

**What the ablation shows.** Run C gives the LLM exactly the same candidates, history, dates and prompt as B;
only the order in which candidates are listed is hash-shuffled. nDCG@10 falls from 0.0269 to 0.0178, below the
unchanged initial order (0.0240): 1 labelled user improves, 7 are unchanged and 3 get worse (Δ −0.356, −0.333,
−0.016) versus the control. The share of picks from the first 10 presented positions falls from 47% to 32%
(median presented position 11 → 19), and picks from the user's own history fall from 3.0 to 2.4 per list.
Valid-only means invert (B 0.0202 vs control 0.0169; C 0.0098 vs 0.0165). So the B gain is mostly the LLM
*keeping* the recency order it was shown and making small swaps; it does not reconstruct recency from the dated
events in its prompt. This matches the position bias reported by Hou et al. and means the candidate order is a
key component, not a neutral presentation detail.

**Failure analysis.** *Invalid outputs (10/100, all fell back to the initial order; 0 parse repairs needed):*
5 contained duplicate ISINs (8–9 unique of 10) and 5 contained exactly one ISIN outside the pool — never an asset
from the user's history, but a hallucinated near-miss code (e.g. GRS426003009 for GRS426003000). The course
CBF-pool run reported 22/100 invalid with the same model on CUDA. *No-op cases:* no valid output was identical
to the initial top-10, and only 2/90 kept the same set; 47% of the LLM's picks come from the first 10 presented
positions (median presented position 11), and on average 3.0 of its 10 picks are assets from the user's own
history. *Pool structure:* the median user has only 2 past Buy-or-Sell assets (max 23), so the recency pool is
mostly the CBF list with a short recency prefix; the intervention is small, which is consistent with a small effect.
*Infrastructure failure:* see the MPS out-of-memory run above. Of the 18 future items, 5 are outside even the recency pool — no reranker can recover them.
89/100 users have no future purchase and score 0 for every method, so the all-user mean moves by at most 0.01
per labelled user.

**Limitations.** 11 labelled users; no significance testing; a single greedy run per configuration; MPS
bfloat16 numerics may differ from the course's CUDA run, which is why A is cited as reported, not re-run here;
the recency fill uses CBF rather than popularity, so the recency control (0.0240) differs from the Latest-buy-or-sell
baseline (0.0271). nDCG@10 measures purchase prediction, not suitability or profit; this is not investment advice.

**Team decisions and open questions.** I am not part of a registered project team, so there was no team
discussion; all decisions below are mine. Decided: Ranker track; keep the course starter, prompt and
`ranker.py` unchanged; change only the candidate pool; use the course's pinned Qwen3-1.7B; run on the
100-user development sample only and keep the official set for final evaluation. Unresolved: the recency pool
size and fill source (CBF vs popularity); whether permutation aggregation or a constrained output format would
remove the 10% invalid outputs; whether the small gain survives a larger development cohort; and how the
official evaluation will treat runtime and caching.

**My contribution.** I chose the candidate-pool question and the shuffle ablation, decided to stop the
out-of-memory MPS run rather than report its fallbacks, ran all baselines and LLM runs on my own machine, and
checked the Latest-buy nDCG@10 result by hand from the raw CSV (above). Code (`hw3/run_ranker.py`,
`pool_coverage.py`, `analyze.py`) was written with an AI coding agent under my direction (see §6).

## 6 AI Usage Disclosure

I used Claude Code (Anthropic, Claude Opus 5.5) as a coding agent: it located the course starter, wrote
`hw3/*.py`, ran the experiments and drafted this report. The LLM *under test* is Qwen3-1.7B run locally;
Claude produced no recommendations. I reviewed the code, the hand-worked nDCG check and the reported numbers.
The full session export is submitted alongside this PDF.

## References

- Sanz-Cruzado, J., Droukas, N., McCreadie, R. *FAR-Trans: An Investment Dataset for Financial Asset Recommendation.* IJCAI-2024 Fin-RecSys Workshop. arXiv:2407.08692.
- Hou, Y., Zhang, J., Lin, Z., et al. *Large Language Models are Zero-Shot Rankers for Recommender Systems.* ECIR 2024.
- Lyu, H., et al. *LLM-Rec: Personalized Recommendation via Prompting Large Language Models.* Findings of NAACL 2024.
- Qwen Team. *Qwen3 Technical Report.* 2025. Model: huggingface.co/Qwen/Qwen3-1.7B.
- Jin, S. *RecSys-LLMs course repository (far-trans, far-trans-llm).* github.com/dryjins/RecSys-LLMs, commit 86df0e8.
