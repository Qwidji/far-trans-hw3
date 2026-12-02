"""Aggregate HW3 runs: results table, validity, and failure diagnostics."""
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'outputs'
RUNS = {'A_cbf': 'LLMRank, CBF pool (not re-run; course reports 0.0201, 22/100 invalid)',
        'B_recency': 'LLMRank, recency pool (our change)',
        'C_recency_shuffled': 'LLMRank, recency pool, shuffled presentation (ablation)'}


def load_run(name):
    d = OUT / name
    if not (d / 'metrics.json').exists():
        return None
    metrics = json.loads((d / 'metrics.json').read_text())
    per_user = json.loads((d / 'per_user.json').read_text())
    preds = defaultdict(dict)
    for r in csv.DictReader((d / 'predictions.csv').open()):
        preds[(r['method'], r['user_id'])][int(r['rank'])] = r['ISIN']
    preds = {k: [v[i] for i in range(1, 11)] for k, v in preds.items()}
    responses = [json.loads(l) for l in (d / 'final_responses.jsonl').open()]
    gens = [json.loads(l) for l in (d / 'generations.jsonl').open()]
    settings = json.loads((d / 'hw3_settings.json').read_text())
    prompts = {}
    return dict(metrics=metrics, per_user=per_user, preds=preds, responses=responses,
                gens=gens, settings=settings)


def fmt(x):
    return 'n/a' if x is None else f'{x:.4f}'


def main():
    report = {}
    lines = ['| Method | Users | Nonempty | nDCG@10 all | nDCG@10 nonempty |', '|---|---:|---:|---:|---:|']
    base = json.loads((OUT / 'baseline/metrics.json').read_text())
    agg = base['methods']
    for m in ('popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell'):
        a = agg[m]
        lines.append(f"| {m} | {a['users']} | {a['nonempty_truth_users']} | {fmt(a['ndcg_at_10'])} | {fmt(a['ndcg_at_10_nonempty'])} |")
    for name, label in RUNS.items():
        run = load_run(name)
        if run is None:
            lines.append(f'| {label} | — | — | INCOMPLETE | INCOMPLETE |')
            continue
        for m in ('candidate_order_first10', 'llmrank'):
            a = run['metrics'][m]
            lines.append(f"| {name}:{m} | {a['users']} | {a['nonempty_truth_users']} | {fmt(a['ndcg_at_10'])} | {fmt(a['ndcg_at_10_nonempty'])} |")
        resp = run['responses']
        users = [r['user_id'] for r in resp]
        invalid = [r for r in resp if r['error']]
        valid_users = [r['user_id'] for r in resp if not r['error']]
        repaired = sum(r['parse_repaired'] for r in resp)
        identical = sum(run['preds'][('llmrank', u)] == run['preds'][('candidate_order_first10', u)]
                        for u in valid_users)
        same_set = sum(set(run['preds'][('llmrank', u)]) == set(run['preds'][('candidate_order_first10', u)])
                       for u in valid_users)
        # Position bias: where in the *presented* list did the LLM's picks sit?
        pres_pos = []
        hist_hits = []
        for g, r in zip(run['gens'][-len(resp):], resp):
            if r['error']:
                continue
            payload = json.loads(g['prompt'][g['prompt'].index('{'):])
            presented = [c['ISIN'] for c in payload['candidate_assets']]
            hist = {h['ISIN'] for h in payload['buy_history_counts']}
            picks = run['preds'][('llmrank', r['user_id'])]
            pres_pos += [presented.index(i) + 1 for i in picks]
            hist_hits.append(sum(i in hist for i in picks))
        pu = {(r['user_id'], r['method']): r for r in run['per_user']}
        nonempty = [u for u in users if pu[(u, 'llmrank')]['relevant_count'] > 0]
        delta = {u: pu[(u, 'llmrank')]['ndcg_at_10'] - pu[(u, 'candidate_order_first10')]['ndcg_at_10']
                 for u in nonempty}
        valid_mean = lambda m: (sum(pu[(u, m)]['ndcg_at_10'] for u in valid_users) / len(valid_users)) if valid_users else None
        secs = [g['response']['seconds'] for g in run['gens'][-len(resp):] if not g['cache_hit']]
        report[name] = {
            'label': label, 'invalid': len(invalid), 'parse_repaired': repaired,
            'invalid_errors': sorted({r['error'].split(':')[1].strip() if ':' in r['error'] else r['error'] for r in invalid}),
            'valid_users': len(valid_users),
            'valid_identical_to_initial_order': identical,
            'valid_same_set_as_initial_top10': same_set,
            'valid_only_mean_llmrank': valid_mean('llmrank'),
            'valid_only_mean_control': valid_mean('candidate_order_first10'),
            'presented_position_of_picks_median': statistics.median(pres_pos) if pres_pos else None,
            'share_picks_from_presented_top10': (sum(p <= 10 for p in pres_pos) / len(pres_pos)) if pres_pos else None,
            'mean_picks_in_history': (sum(hist_hits) / len(hist_hits)) if hist_hits else None,
            'nonempty_users_delta_vs_control': {u: round(d, 4) for u, d in delta.items()},
            'nonempty_better/same/worse': [sum(d > 1e-12 for d in delta.values()),
                                          sum(abs(d) <= 1e-12 for d in delta.values()),
                                          sum(d < -1e-12 for d in delta.values())],
            'new_call_seconds_total': sum(secs), 'new_call_seconds_mean': (sum(secs) / len(secs)) if secs else None,
            'new_calls': len(secs),
            'input_tokens_mean': statistics.mean(g['response']['input_tokens'] for g in run['gens'][-len(resp):]),
            'timing': run['settings']['timing_seconds'],
            'model': {k: run['settings']['ranker_metadata'].get(k) for k in
                      ('model', 'resolved_revision', 'device', 'dtype', 'torch_version', 'transformers_version')},
        }
    text = '\n'.join(lines)
    print(text)
    print(json.dumps(report, indent=1))
    (OUT / 'hw3_summary.md').write_text(text + '\n')
    (OUT / 'hw3_diagnostics.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
