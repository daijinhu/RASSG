"""Verify release hashes, audio manifests, trace alignment, and prediction arrays."""
import hashlib
import json
import wave
from pathlib import Path
import numpy as np
from dualclock.io import read_jsonl, read_traces
from dualclock.prediction_io import load_predictions

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        while chunk := handle.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def main():
    hashes = {}
    for line in (ROOT / 'SHA256SUMS').read_text().splitlines():
        expected, name = line.split('  ', 1)
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError(f'Path outside repository: {name}')
        actual = digest(path)
        if actual != expected:
            raise ValueError(f'Checksum mismatch: {name}')
        hashes[name] = actual
    all_ids = set()
    test_traces = None
    for split, expected in json.loads((ROOT / 'data/recast/counts.json').read_text()).items():
        traces = read_traces(ROOT / f'data/recast/{split}.jsonl')
        manifest = read_jsonl(ROOT / f'data/recast/{split}.manifest.jsonl')
        ids = {t.trace_id for t in traces}
        assert len(traces) == len(manifest) == len(ids) == expected
        assert ids == {r['id'] for r in manifest} and not all_ids & ids
        all_ids.update(ids)
        for row in manifest:
            assert hashes[row['audio_path']] == row['sha256']
            with wave.open(str(ROOT / row['audio_path']), 'rb') as audio:
                assert audio.getframerate() == row['sample_rate'] == 16000
                assert abs(audio.getnframes() / audio.getframerate() - row['duration_s']) < 1 / 16000
        print(f'{split}: {len(traces)} aligned recordings and verified waveforms')
        if split == 'test':
            test_traces = traces
    arrivals = {r['trace_id']: r['arrivals'] for r in read_jsonl(ROOT / 'data/recast/arrivals.jsonl')}
    assert set(arrivals) == {t.trace_id for t in test_traces}
    for rows in arrivals.values():
        assert all(a[0] <= b[0] for a, b in zip(rows, rows[1:]))
    for seed in range(3):
        predictions = load_predictions(ROOT / f'data/recast/predictions_seed{seed}.npz')
        assert set(predictions) == set(arrivals)
        for trace in test_traces:
            p = predictions[trace.trace_id]
            np.testing.assert_allclose(p.times, [o.time_s for o in trace.observations], rtol=0, atol=1e-12)
            np.testing.assert_allclose(p.ongoing + p.future_cdf[:, -1] + p.terminal + p.tail + p.no_event,
                                       1, rtol=0, atol=2e-6)
            assert np.all(np.diff(p.future_cdf, axis=1) >= -1e-12)
        print(f'seed {seed}: all prediction arrays aligned and normalized')
    print(f'Verified {len(hashes)} release files.')


if __name__ == '__main__':
    main()
