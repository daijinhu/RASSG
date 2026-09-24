"""Portable, pickle-free arrays for frozen event forecasts."""
import numpy as np
from .claim_model import Prediction


def load_predictions(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
        result = {}
        for i, trace_id in enumerate(data['trace_ids']):
            span = slice(data['offsets'][i], data['offsets'][i + 1])
            result[str(trace_id)] = Prediction(
                data['times'][span], data['ongoing'][span], data['future_cdf'][span],
                data['terminal'][span], tuple(data['horizons']),
                data['tail'][span], data['no_event'][span],
            )
    return result


def save_predictions(path, predictions):
    ids = sorted(predictions)
    offsets = np.cumsum([0] + [len(predictions[i].times) for i in ids])
    arrays = {k: np.concatenate([getattr(predictions[i], k) for i in ids])
              for k in ('times', 'ongoing', 'future_cdf', 'terminal', 'tail', 'no_event')}
    np.savez_compressed(path, trace_ids=np.asarray(ids), offsets=offsets,
                        horizons=np.asarray(predictions[ids[0]].horizons), **arrays)
