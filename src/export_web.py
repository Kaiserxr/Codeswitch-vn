"""Train the five models and write web/model.js, so web/index.html can tag text in the browser.

    python src/export_web.py      run again after changing the training data, features or test sets

No sentence from data/canvec/ or data/real/ is written: only scores, and single words and letter
pieces that revisions 3 and 4 learned from the real comments.
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from canvec import MARKED as CANVEC, load_canvec_marked
from compare import TEST_B, TRAIN, load_labeled, revision3_data, rule_label, score
from tagger import COMMON_EN, accuracy, features, load_marked, no_accent_copy, train

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "web", "model.js")
REAL_C = os.path.join(HERE, "..", "data", "real", "test_marked.txt")
REAL_D = os.path.join(HERE, "..", "data", "real", "test2_marked.txt")


def export_model(key, name, model):
    vec, clf = model.steps[0][1], model.steps[1][1]
    names = vec.get_feature_names_out()
    if len(clf.classes_) == 2:                     # one weight per clue; positive points to VI
        assert list(clf.classes_) == ["EN", "VI"]
        weights = {f: round(float(w), 4) for f, w in zip(names, clf.coef_[0])}
        bias = round(float(clf.intercept_[0]), 4)
    else:                                          # one weight per label for each clue
        assert list(clf.classes_) == ["EN", "OTHER", "VI"]
        weights = {f: [round(float(w), 4) for w in ws] for f, ws in zip(names, clf.coef_.T)}
        bias = [round(float(b), 4) for b in clf.intercept_]
    return {"key": key, "name": name, "lexicon": model.use_lexicon, "bias": bias, "weights": weights}


def main():
    tr = load_marked(TRAIN)
    both = tr + no_accent_copy(tr)
    models = [("baseline", "Baseline", train(tr)),
              ("revised", "Revision 1", train(both)),
              ("revised2", "Revision 2", train(both, use_lexicon=True))]
    rev3 = revision3_data(tr)
    if rev3 is None or not os.path.exists(REAL_D):
        raise SystemExit("Revisions 3 and 4 need the labeled files in data/real/. See the README.")
    models.append(("revised3", "Revision 3", train(rev3, use_lexicon=True)))
    models.append(("revised4", "Revision 4", train(revision3_data(tr, shorthand=True), use_lexicon=True)))

    if not os.path.exists(CANVEC):
        raise SystemExit("data/canvec/canvec_marked.txt is missing. See the README, then run src/canvec.py prelabel.")
    canvec, mine = load_canvec_marked(CANVEC), load_marked(TEST_B)
    tests = [("Family conversation, with accents", canvec),
             ("Same conversation, accents removed", no_accent_copy(canvec)),
             ("Chat sentences, no accents", mine)]
    real_d = load_labeled(REAL_D)
    tests += [("Real comments, first set", load_labeled(REAL_C)), ("Real comments, second set", real_d)]

    rows = []
    for name, data in tests:
        n = sum(lab != "OTHER" for _, labs in data for lab in labs)
        # No score where it would be unfair: a tone-mark rule wrote the CanVEC labels, and revisions 3
        # and 4 were trained on the first set of real comments.
        rule = None if "conversation" in name else score(data, [[rule_label(w) for w in t] for t, _ in data])[0]
        rows.append({"name": name, "sentences": len(data), "words": n, "rule": rule,
                     "scores": [None if key in ("revised3", "revised4") and name == "Real comments, first set" else accuracy(m, data)[0]
                                for key, _, m in models]})
    guesses = [[rule_label(w) for w in t] for t, _ in real_d]
    english = {"Word-list rule": score(real_d, guesses)[3]["EN"]}
    for _, name, m in models:
        english[name] = score(real_d, [list(m.predict(features(m, t))) for t, _ in real_d])[3]["EN"]

    misses = []
    for toks, labs in mine:
        guess = models[-1][2].predict(features(models[-1][2], toks))
        misses += [{"sentence": " ".join(toks), "word": w, "expected": g, "got": str(p)}
                   for w, g, p in zip(toks, labs, guess) if g != "OTHER" and g != p]

    payload = {"common": sorted(COMMON_EN), "models": [export_model(*m) for m in models],
               "tests": rows, "english": english, "misses": misses, "trainSentences": len(tr)}
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("// Written by src/export_web.py. Do not edit by hand.\nglobalThis.TAGGER_DATA = ")
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";\n")
    print(f"wrote {os.path.normpath(OUT)} ({os.path.getsize(OUT) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
