"""Tiny text demo: route a support message to an intent.

    python -m mldemo.text_intent

data/intents.csv holds 48 short messages written by hand for this demo
(4 intents x 12). It is a teaching example, not real customer data.

Features, as in the practice question on intent classification:
  - TF-IDF on words and word pairs ("not cancel" is a pair a single-word
    model would miss)
  - TF-IDF on character n-grams inside words, which tolerates typos
    such as "cancell" or "pasue"
Model: logistic regression with class weights, scored by macro F1 so
every intent counts equally. A real system with similar intents would
fine-tune a pretrained encoder; this shows the baseline it must beat.

Semantic tests (the second practice question): paraphrases must keep the
intent, and negation must change it.
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline, make_union

from mldemo import config

PARAPHRASES = [  # (message, expected intent) never seen in training
    ("I can't get into my account", "login"),
    ("please stop my subscription completely", "cancel"),
    ("put my membership on pause", "pause"),
    ("you billed me two times", "billing"),
]
NEGATION_PAIRS = [  # same words, opposite meaning -> different intents
    ("cancel my plan", "cancel"),
    ("do not cancel my plan, pause it", "pause"),
]
# The hard case: negation with no other clue word. Anything but "cancel"
# is acceptable. A bag-of-words model usually fails this, because the
# strongest word is still "cancel". That failure is the point: it is why
# negation tests belong in the test suite, and why an encoder that reads
# word order is the next step.
HARD_NEGATION = "please don't cancel my account"


def model():
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
    )
    return make_pipeline(features, LogisticRegression(C=10, class_weight="balanced", max_iter=2000))


def load():
    df = pd.read_csv(config.DATA_DIR / "intents.csv")
    return df["text"], df["intent"]


def run():
    X, y = load()
    folds = StratifiedKFold(4, shuffle=True, random_state=config.SEED)
    f1 = cross_val_score(model(), X, y, cv=folds, scoring="f1_macro")
    m = model().fit(X, y)
    cases = PARAPHRASES + NEGATION_PAIRS
    got = m.predict([t for t, _ in cases])
    results = [{"text": t, "expected": e, "got": g, "pass": e == g} for (t, e), g in zip(cases, got, strict=False)]
    hard = m.predict([HARD_NEGATION])[0]
    results.append({"text": HARD_NEGATION, "expected": "not cancel", "got": hard, "pass": hard != "cancel"})
    return {"cv_macro_f1": float(f1.mean()), "tests": results,
            "pass_rate": sum(r["pass"] for r in results) / len(results)}


if __name__ == "__main__":
    out = run()
    print(f"cross-validated macro F1: {out['cv_macro_f1']:.3f}")
    for r in out["tests"]:
        print(f"{'PASS' if r['pass'] else 'FAIL'}  {r['text']!r}: expected {r['expected']}, got {r['got']}")
    print(f"semantic tests passed: {out['pass_rate']:.0%}")
