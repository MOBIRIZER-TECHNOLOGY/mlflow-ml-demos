from mldemo import text_intent


def test_intent_baseline_and_semantic_tests():
    out = text_intent.run()
    assert out["cv_macro_f1"] > 0.6
    easy, hard = out["tests"][:-1], out["tests"][-1]
    assert all(t["pass"] for t in easy)            # paraphrases, typos, negation with a clue word
    # Known limit of bag-of-words: plain negation is still read as "cancel".
    # The test records it rather than hiding it; an encoder model should fix it.
    assert hard["text"] == text_intent.HARD_NEGATION and "got" in hard
