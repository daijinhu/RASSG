"""Evaluate RASSG and five shared-stream baselines on ReCAST."""
import argparse
import gzip
import json
from pathlib import Path

from dualclock import claim_executor as executor
from dualclock.baselines import execute, score
from dualclock.update_execution import simulate_claim_trace as update_replay
from dualclock.controller import consensus_state, controller
from dualclock.io import read_json, read_jsonl, read_traces, write_json
from dualclock.prediction_io import load_predictions
from dualclock.schema import ActionProfile
from dualclock.claim_statistics import summarize_claim_rows, paired_claim_bootstrap

ROOT = Path(__file__).resolve().parents[1]
MAIN_METHODS = ('rassg', 'eou', 'local_agreement', 'confidence', 'stream_rag', 'speculative')
METHODS = MAIN_METHODS + ('no_cancel', 'no_reuse', 'consensus_1', 'consensus_2', 'consensus_4')


def replay(trace, action, prediction, arrivals, clock, seed, method):
    if method in ('stream_rag', 'speculative'):
        physical = execute(trace.observations, arrivals, action, clock,
                           'fixed_interval' if method == 'stream_rag' else 'speculative_revision')
        row = score(physical, trace, action, clock, lambda value: value == trace.final_value)
        row.update(seed=seed, corrected=bool(trace.metadata.get('has_correction', True)))
        return row
    config = executor.ControlConfig(family='global_q' if method == 'confidence' else 'eou')
    if method in ('eou', 'confidence'):
        return executor.simulate_claim_trace(trace, action, config, clock=clock, seed=seed)
    n = int(method[-1]) if method.startswith('consensus_') else (2 if method == 'local_agreement' else 3)
    gates, counts = consensus_state(trace, arrivals, n)
    with controller(gates, counts, 0.0, False):
        if method in ('local_agreement', 'no_cancel'):
            original = executor.choose_action
            executor.choose_action = lambda obs, i, p, a, c, k, now, active: (
                'CONTINUE' if active is not None else original(obs, i, p, a, c, k, now, active))
        if method == 'no_reuse':
            return update_replay(trace, action, config, prediction, clock=clock, seed=seed, reset_update_progress=True)
        return executor.simulate_claim_trace(trace, action, config, prediction, clock=clock, seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/recast')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/evaluation.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/evaluation')
    parser.add_argument('--cohort', choices=('prospective', 'all'), default='prospective')
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(MAIN_METHODS))
    parser.add_argument('--seeds', nargs='+', type=int, choices=(0, 1, 2), default=[0, 1, 2])
    parser.add_argument('--limit', type=int, help='Small smoke run; not a full benchmark result')
    parser.add_argument('--bootstrap', type=int, default=2000, help='Use 0 to skip intervals')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.bootstrap < 0:
        parser.error('--bootstrap must be nonnegative')
    config = read_json(args.config)
    traces = read_traces(args.data / 'test.jsonl')
    if args.cohort == 'prospective':
        traces = [t for t in traces if t.metadata['target_regime'] in ('prospective_short', 'prospective_long')]
    if args.limit:
        traces = traces[:args.limit]
    arrivals = {r['trace_id']: r['arrivals'] for r in read_jsonl(args.data / 'arrivals.jsonl')}
    actions = [ActionProfile(**a) for a in config['actions']]
    clock = executor.ExecutionClock(**config['clock'])
    rows = {m: [] for m in args.methods}
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        predictions = load_predictions(args.data / f'predictions_seed{seed}.npz')
        for method in args.methods:
            part = [replay(t, a, predictions[t.trace_id], arrivals[t.trace_id], clock, seed, method)
                    for a in actions for t in traces]
            rows[method].extend(part)
            with gzip.open(args.output / f'{method}_seed{seed}.jsonl.gz', 'wt') as handle:
                for row in part:
                    handle.write(json.dumps(row, allow_nan=False) + '\n')
            print(f'{method}, seed {seed}: {len(part)} trajectories', flush=True)
    summary = {m: summarize_claim_rows(rs) for m, rs in rows.items()}
    result = {'cohort': args.cohort, 'smoke_test': args.limit is not None, 'methods': summary}
    if args.bootstrap and 'rassg' in rows:
        result['paired_comparisons'] = {
            m: paired_claim_bootstrap(rows['rassg'], rs, n_resamples=args.bootstrap,
                                      bootstrap_seed=20260923)
            for m, rs in rows.items() if m != 'rassg'}
    write_json(args.output / 'summary.json', result)
    print(json.dumps({m: r['metrics'] for m, r in summary.items()}, indent=2))


if __name__ == '__main__':
    main()
