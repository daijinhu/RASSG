"""Train the causal GRU head on the released source split."""
import argparse
from pathlib import Path
from dualclock.claim_model import ClaimModelConfig, fit_claim_model
from dualclock.io import read_json, read_traces

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/recast')
    parser.add_argument('--seed', type=int, choices=(0, 1, 2), default=0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = read_json(ROOT / 'configs/model.json')
    config['seed'] = args.seed
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fit_claim_model(read_traces(args.data / 'train.jsonl'),
                    read_traces(args.data / 'selection.jsonl'),
                    ClaimModelConfig(**config), args.output)
    print(f'Saved model to {args.output}')


if __name__ == '__main__':
    main()
