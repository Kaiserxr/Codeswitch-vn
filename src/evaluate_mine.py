"""Test set B: our own chat-style sentences typed without accent marks (data/test_mine.txt).

    python src/evaluate_mine.py      -> accuracy of all three models + every error
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tagger import load_marked, train, no_accent_copy, features

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "..", "data", "train_marked.txt")
TEST = os.path.join(HERE, "..", "data", "test_mine.txt")

if __name__ == "__main__":
    tr, test = load_marked(TRAIN), load_marked(TEST)
    n_words = sum(len(t) for t, _ in test)
    print(f"Test set B: {len(test)} sentences, {n_words} words, no accent marks")
    models = [("baseline", train(tr)),
              ("revised", train(tr + no_accent_copy(tr))),
              ("revised2", train(tr + no_accent_copy(tr), use_lexicon=True))]
    for name, m in models:
        errors = []
        for toks, labs in test:
            for w, gold, p in zip(toks, labs, m.predict(features(m, toks))):
                if gold != p:
                    errors.append(f"{w}: expected {gold}, got {p}")
        print(f"{name:10}{1 - len(errors) / n_words:>7.1%}  ({len(errors)} errors)")
        if name != "baseline":
            for e in errors:
                print("            " + e)
