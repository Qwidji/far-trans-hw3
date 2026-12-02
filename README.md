# FAR-Trans HW3 — LLM Ranker: CBF vs recency candidate pool (development study)

Bui Duc Trung · LLM4Rec (GSB), Homework 3. Development results on the 100-user teaching sample, not official scores.

Setup (Apple silicon):
```bash
git clone https://github.com/dryjins/RecSys-LLMs.git   # course code, commit 86df0e8
# download FAR-Trans.zip from https://researchdata.gla.ac.uk/1658/ and unzip to data/FAR-Trans
python3 -m venv .venv && .venv/bin/pip install mlx-lm huggingface_hub
.venv/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-1.7B', revision='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'))"
.venv/bin/python -m mlx_lm convert --hf-path <snapshot path> --mlx-path models/qwen3-1.7b-mlx-bf16 --dtype bfloat16
```
Runs:
```bash
(cd RecSys-LLMs/project/far-trans && python3 starter.py run --data-dir ../../../data/FAR-Trans --output-dir ../../../outputs/baseline)
.venv/bin/python hw3/run_ranker.py --data-dir data/FAR-Trans --output-dir outputs/B_recency --pool recency
.venv/bin/python hw3/run_ranker.py --data-dir data/FAR-Trans --output-dir outputs/C_recency_shuffled --pool recency --shuffle-seed 42
.venv/bin/python hw3/run_ranker.py --data-dir data/FAR-Trans --output-dir outputs/A_cbf --pool cbf   # optional, not run in HW3
.venv/bin/python hw3/pool_coverage.py && .venv/bin/python hw3/analyze.py
```
`results/` holds aggregate metrics, settings and protocol hash only (no customer-level outputs). Paper: `paper/hw3_paper.md`.
