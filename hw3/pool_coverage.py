"""Post-hoc diagnostic (uses truth, never fed to a model): pool recall and ceilings."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_ranker  # noqa: E402

root = run_ranker.ROOT
args = SimpleNamespace(starter_dir=root / 'RecSys-LLMs/project/far-trans',
                       data_dir=root / 'data/FAR-Trans', cutoff='2021-06-01',
                       horizon_days=30, max_users=100, candidate_count=50)
base = run_ranker.data_adapter.load(args)
starter, truth, users = base[0], base[3], base[8]['users']
out = {}
for pool in ('cbf', 'recency'):
    b, info = run_ranker.apply_pool(base, pool, 50)
    ctx = b[4]
    rows = []
    for uid in users:
        ids = [r['id'] for r in ctx[uid]['candidate_assets']]
        rel = truth.get(uid, set()) & set(ctx[uid]['eligible_asset_ids'])
        if not rel:
            continue
        in_pool = rel & set(ids)
        # Oracle: best possible nDCG@10 by reordering only this pool.
        oracle = sorted(ids, key=lambda i: (i not in rel, ids.index(i)))[:10]
        rows.append({'user': uid, 'truth': len(rel), 'in_pool': len(in_pool),
                     'in_first10': len(rel & set(ids[:10])),
                     'first10_ndcg': starter.ndcg10(ids[:10], rel),
                     'oracle_ndcg': starter.ndcg10(oracle, rel),
                     'prefix_len': info[uid]['recency_prefix_len']})
    out[pool] = {'nonempty_users': len(rows),
                 'truth_items': sum(r['truth'] for r in rows),
                 'truth_in_pool': sum(r['in_pool'] for r in rows),
                 'truth_in_first10': sum(r['in_first10'] for r in rows),
                 'users_with_any_truth_in_pool': sum(r['in_pool'] > 0 for r in rows),
                 'mean_first10_ndcg_all100': sum(r['first10_ndcg'] for r in rows) / 100,
                 'mean_oracle_ndcg_all100': sum(r['oracle_ndcg'] for r in rows) / 100,
                 'per_user': rows}
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'per_user'} for k, v in out.items()}, indent=1))
(root / 'outputs').mkdir(exist_ok=True)
(root / 'outputs/pool_coverage.json').write_text(json.dumps(out, indent=1))
