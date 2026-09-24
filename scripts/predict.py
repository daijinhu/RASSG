"""Run the trained causal predictor and event calibration on supplied traces."""
import argparse
from pathlib import Path
from dualclock.io import read_traces
from dualclock.claim_model import predict_claim_model
from dualclock.claim_temporal_regression import load_temporal_regression, replace_temporal_shape
from dualclock.calibration import predict_probability, rescale_event_mass
from dualclock.prediction_io import save_predictions

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'data/recast/test.jsonl')
    parser.add_argument('--seed', type=int, choices=(0, 1, 2), default=0)
    parser.add_argument('--checkpoints', type=Path, default=ROOT / 'checkpoints')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    traces = read_traces(args.input)
    raw = predict_claim_model(args.checkpoints / f'model_seed{args.seed}.pt', traces)
    shaped = replace_temporal_shape(load_temporal_regression(args.checkpoints / 'duration_model.json'), traces, raw)
    predictions = {t.trace_id: rescale_event_mass(shaped[t.trace_id], predict_probability(
        args.checkpoints / 'event_calibration.json', t)) for t in traces}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_predictions(args.output, predictions)
    print(f'Saved {len(predictions)} trace predictions to {args.output}')


if __name__ == '__main__':
    main()
