"""Train the three models and write web/model.js, so web/index.html can tag text in the browser.

    python src/export_web.py      run again after changing the training data, features or test sets

Only scores leave data/canvec/ and data/real/. No sentence from those folders is written.
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from canvec import MARKED as CANVEC, load_canvec_marked
from compare import TEST_B, TRAIN, load_labeled
from tagger import COMMON_EN, accuracy, features, load_marked, no_accent_copy, train

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "web", "model.js")
REAL = os.path.join(HERE, "..", "data", "real", "test_marked.txt")


def export_model(key, name, model):
    vec, clf = model.steps[0][1], model.steps[1][1]
    assert list(clf.classes_) == ["EN", "VI"]      # so a positive weight points to VI
    weights = {f: round(float(w), 4) for f, w in zip(vec.get_feature_names_out(), clf.coef_[0])}
    return {"key": key, "name": name, "lexicon": model.use_lexicon,
            "bias": round(float(clf.intercept_[0]), 4), "weights": weights}


def main():
    tr = load_marked(TRAIN)
    both = tr + no_accent_copy(tr)
    models = [("baseline", "Baseline", train(tr)),
              ("revised", "Revision 1", train(both)),
              ("revised2", "Revision 2", train(both, use_lexicon=True))]

    if not os.path.exists(CANVEC):
        raise SystemExit("data/canvec/canvec_marked.txt is missing. See the README, then run src/canvec.py prelabel.")
    canvec, mine = load_canvec_marked(CANVEC), load_marked(TEST_B)
    tests = [("Family conversation, with accents", canvec),
             ("Same conversation, accents removed", no_accent_copy(canvec)),
             ("Chat sentences, no accents", mine)]
    if os.path.exists(REAL):
        tests.append(("Real chat, labeled by hand", load_labeled(REAL)))

    rows = []
    for name, data in tests:
        n = sum(lab != "OTHER" for _, labs in data for lab in labs)
        rows.append({"name": name, "sentences": len(data), "words": n,
                     "scores": [accuracy(m, data)[0] for _, _, m in models]})

    misses = []
    for toks, labs in mine:
        guess = models[-1][2].predict(features(models[-1][2], toks))
        misses += [{"sentence": " ".join(toks), "word": w, "expected": g, "got": str(p)}
                   for w, g, p in zip(toks, labs, guess) if g != p]

    payload = {"common": sorted(COMMON_EN), "models": [export_model(*m) for m in models],
               "tests": rows, "misses": misses, "trainSentences": len(tr)}
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("// Written by src/export_web.py. Do not edit by hand.\nglobalThis.TAGGER_DATA = ")
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";\n")
    print(f"wrote {os.path.normpath(OUT)} ({os.path.getsize(OUT) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
