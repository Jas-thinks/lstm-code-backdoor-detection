"""Reference BLEU-4 evaluator (macro-averaged corpus BLEU).

This is the exact `smooth_bleu.py` vendored from the AFRAIDOOR / LSTM reference
project (`CodeT5/evaluator/smooth_bleu.py`), so the PLBART numbers reported here are
computed with the same tokenisation/scoring as the earlier LSTM study and can be
compared directly with its published BLEU-4 values.

Score layout: [BLEU-4 (macro), BLEU-3, BLEU-2, BLEU-4 (corpus), BLEU-1] with the
first entry being the number the reference project reports.
"""
import runpy
from pathlib import Path

_MODULE = runpy.run_path(str(Path(__file__).with_name("smooth_bleu.py")))


def bleu_score(references, predictions):
    """references/predictions: equal-length lists of strings."""
    assert len(references) == len(predictions) > 0
    gold = {str(i): [r] for i, r in enumerate(references)}
    pred = {str(i): [p] for i, p in enumerate(predictions)}
    scores = _MODULE["bleuFromMaps"](gold, pred)
    return {
        "bleu4_macro": round(scores[0], 4),
        "bleu3": round(scores[1], 4),
        "bleu2": round(scores[2], 4),
        "bleu4_corpus": round(scores[3], 4),
        "bleu1": round(scores[4], 4),
        "evaluator": "CodeT5/evaluator/smooth_bleu.py (reference project), macro-averaged, "
                     "case-insensitive, punctuation-split, 4-gram",
    }
