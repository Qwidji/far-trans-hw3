"""HW3: LLM Ranker over two candidate pools (CBF vs recency), on Apple MPS.

Reuses the course code unchanged:
  - starter.py   (data policy, users, baselines, nDCG@10)  via data_adapter.load
  - ranker.py    (prompt, parser, fallback, result writing) via ranker.run
Only two things are added here:
  1. --pool recency: replace each user's 50 CBF candidates by a recency pool
     (all past Buy-or-Sell assets ordered by latest date, ISIN tie-break,
     then filled from the user's CBF order to 50). Same users, same eligible set.
  2. An MPS generator (the course runtime supports only cuda/cpu, and fp32 CPU
     does not fit Qwen3-1.7B comfortably in 8 GB).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LLM_DIR = ROOT / 'RecSys-LLMs' / 'project' / 'far-trans-llm'
sys.path.insert(0, str(LLM_DIR))

import data_adapter  # noqa: E402
import ranker  # noqa: E402
from runtime import LoggedGenerator  # noqa: E402


def recency_pool(context, events, size):
    """Past Buy-or-Sell assets by latest date desc (ISIN asc), then CBF fill."""
    allowed = set(context['eligible_asset_ids'])
    last = {}
    for timestamp, isin, _kind in events:
        if isin in allowed and timestamp < context['cutoff']:
            if isin not in last or timestamp > last[isin]:
                last[isin] = timestamp
    prefix = sorted(last, key=lambda i: (-date.fromisoformat(last[i]).toordinal(), i))
    pool, seen = [], set()
    for isin in prefix + [row['id'] for row in context['candidate_assets']]:
        if isin not in seen:
            pool.append(isin)
            seen.add(isin)
        if len(pool) == size:
            break
    if len(pool) < size:  # CBF list already has `size` items, so this never triggers
        raise ValueError('recency pool shorter than candidate count')
    return pool, len(prefix)


def apply_pool(bundle, pool_name, size):
    starter, assets, history, truth, contexts, baseline, events, pop, manifest = bundle
    contexts = copy.deepcopy(contexts)
    info = {}
    for uid in manifest['users']:
        ctx = contexts[uid]
        if pool_name == 'recency':
            ids, n_prefix = recency_pool(ctx, events.get(uid, ()), size)
            ctx['candidate_assets'] = [{'id': i} for i in ids]
        else:
            ids = [row['id'] for row in ctx['candidate_assets']]
            n_prefix = None
        info[uid] = {'pool_sha256': hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                     'recency_prefix_len': n_prefix}
    return (starter, assets, history, truth, contexts, baseline, events, pop, manifest), info


class MPSGenerator:
    """Same chat template / greedy settings as runtime.LocalGenerator, on mps."""

    def __init__(self, model, revision, device, dtype_name):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device
        dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[dtype_name]
        kw = {'local_files_only': True, 'trust_remote_code': False, 'revision': revision}
        self.tokenizer = AutoTokenizer.from_pretrained(model, **kw)
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype, **kw)
        self.model.to(device).eval()
        self.metadata = {'model': model, 'requested_revision': revision,
                         'resolved_revision': getattr(self.model.config, '_commit_hash', None),
                         'device': device, 'dtype': str(dtype),
                         'torch_version': torch.__version__,
                         'transformers_version': transformers.__version__,
                         'tokenizer_class': type(self.tokenizer).__name__,
                         'do_sample': False, 'thinking': False, 'context_limit': 8192}

    def _sync(self):
        if self.device == 'mps':
            self.torch.mps.synchronize()

    def generate(self, prompt, max_new_tokens=160):
        text = self.tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                                                  tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
        inputs = self.tokenizer(text, return_tensors='pt').to(self.device)
        n = inputs['input_ids'].shape[1]
        if n + max_new_tokens > 8192:
            raise ValueError('Prompt exceeds the fixed context budget')
        self._sync()
        t0 = time.perf_counter()
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tokenizer.eos_token_id)
        self._sync()
        tokens = out[0, n:]
        return {'text': self.tokenizer.decode(tokens, skip_special_tokens=True),
                'input_tokens': n, 'output_tokens': len(tokens),
                'seconds': time.perf_counter() - t0}


class MLXGenerator:
    """Same model weights (converted locally to MLX bf16, no requantisation),
    same chat template with thinking off, greedy decoding (temperature 0)."""

    def __init__(self, mlx_path, model, revision):
        import mlx.core as mx
        import mlx_lm
        from mlx_lm.sample_utils import make_sampler
        self.mlx_lm = mlx_lm
        self.model, self.tokenizer = mlx_lm.load(mlx_path)
        self.sampler = make_sampler(temp=0.0)
        self.metadata = {'model': model, 'requested_revision': revision,
                         'resolved_revision': revision, 'device': 'mlx-metal',
                         'dtype': 'bfloat16', 'backend': 'mlx_lm ' + mlx_lm.__version__,
                         'mlx_version': mx.__version__, 'local_weights': str(mlx_path),
                         'do_sample': False, 'thinking': False, 'context_limit': 8192}

    def generate(self, prompt, max_new_tokens=160):
        text = self.tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                                                  tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        n = len(ids)
        if n + max_new_tokens > 8192:
            raise ValueError('Prompt exceeds the fixed context budget')
        t0 = time.perf_counter()
        out_tokens = []
        for resp in self.mlx_lm.stream_generate(self.model, self.tokenizer, ids,
                                                max_tokens=max_new_tokens, sampler=self.sampler):
            out_tokens.append(resp.token)
        out = self.tokenizer.decode(out_tokens, skip_special_tokens=True)
        return {'text': out, 'input_tokens': n, 'output_tokens': len(out_tokens),
                'seconds': time.perf_counter() - t0}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--pool', choices=['cbf', 'recency'], required=True)
    p.add_argument('--shuffle-seed', type=int)
    p.add_argument('--max-users', type=int, default=100)
    p.add_argument('--candidate-count', type=int, default=50)
    p.add_argument('--history-events', type=int, default=15)
    p.add_argument('--model', default='Qwen/Qwen3-1.7B')
    p.add_argument('--revision', default='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e')
    p.add_argument('--device', default='mlx', choices=['mlx', 'mps', 'cpu'])
    p.add_argument('--mlx-path', default=str(ROOT / 'models' / 'qwen3-1.7b-mlx-bf16'))
    p.add_argument('--dtype', default='bf16', choices=['bf16', 'fp16', 'fp32'])
    p.add_argument('--on-invalid', default='fallback', choices=['error', 'fallback'])
    p.add_argument('--prepare-only', action='store_true')
    args = p.parse_args(argv)
    args.starter_dir = ROOT / 'RecSys-LLMs' / 'project' / 'far-trans'
    args.cutoff, args.horizon_days = '2021-06-01', 30

    t_prep = time.perf_counter()
    bundle = data_adapter.load(args)
    bundle, pool_info = apply_pool(bundle, args.pool, args.candidate_count)
    prep_seconds = time.perf_counter() - t_prep

    args.output_dir.mkdir(parents=True, exist_ok=True)
    generator = None
    load_seconds = 0.0
    if not args.prepare_only:
        t_load = time.perf_counter()
        backend = (MLXGenerator(args.mlx_path, args.model, args.revision) if args.device == 'mlx'
                   else MPSGenerator(args.model, args.revision, args.device, args.dtype))
        generator = LoggedGenerator(backend, args.output_dir)
        load_seconds = time.perf_counter() - t_load
    t_gen = time.perf_counter()
    meta = ranker.run(args, bundle, generator)
    gen_seconds = time.perf_counter() - t_gen
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (args.output_dir / 'hw3_settings.json').write_text(json.dumps({
        'settings': settings, 'pool_info': pool_info,
        'timing_seconds': {'data_prep': prep_seconds, 'model_load': load_seconds,
                           'recommendation_generation_wall': gen_seconds},
        'ranker_metadata': meta}, indent=2) + '\n')
    print(json.dumps({'prep_s': round(prep_seconds, 1), 'load_s': round(load_seconds, 1),
                      'gen_s': round(gen_seconds, 1)}))


if __name__ == '__main__':
    main()
