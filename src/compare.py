"""Compare the tagger with other methods on one hand-labeled file.

    python src/compare.py                               test set B (small, drafted with Claude)
    python src/compare.py data/real/test_marked.txt     your own labeled sentences
    python src/compare.py <file> --xlmr                 also fine-tune XLM-R (pip install -r requirements-compare.txt;
                                                        downloads about 1.1 GB the first time)

Marks: *word = EN, word = VI, ~word = OTHER (not scored), ?word = undecided (refused).

Do not use this on the CanVEC sample: its labels came from a tone-mark rule, so a
rule-based method would score close to 100% there without being good.
"""
import argparse, os, random, re, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tagger import COMMON_EN, features, load_marked, no_accent_copy, shorthand_copy, normalize, strip_accents, train

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "..", "data", "train_marked.txt")
TEST_B = os.path.join(HERE, "..", "data", "test_mine.txt")
MARKS = {"*": "EN", "~": "OTHER", "?": "UNDECIDED"}

# Spelling pattern of one Vietnamese syllable once accents are removed.
VN_SYLLABLE = re.compile(
    r"(ngh|ch|gh|gi|kh|ng|nh|ph|qu|th|tr|[bcdghklmnprstvx])?"
    r"(ieu|yeu|oai|oay|uay|uoi|uou|uya|uye|uyu|ie|ye|ia|ua|uo|ue|uy|oa|oe|oo|ai|ao|au|ay|eo|eu|iu|oi|ui|uu|[aeiouy])"
    r"(ch|ng|nh|[cmnpt])?")


def load_labeled(path):
    """Read a marked file. Punctuation around words is dropped; '?word' stops the run."""
    data = []
    with open(path, encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            line = normalize(line.strip())
            if not line or line.startswith("#"):
                continue
            toks, labs = [], []
            for raw in line.split():
                label = MARKS.get(raw[0], "VI")
                word = re.sub(r"^[^\w']+|[^\w']+$", "", raw)
                if not word:
                    continue          # punctuation or emoji on its own
                if label == "UNDECIDED":
                    raise SystemExit(f"{path}, line {n}: '{raw}' is still undecided. Settle it, then run again.")
                toks.append(word)
                labs.append(label)
            if toks:
                data.append((toks, labs))
    if not any(lab != "OTHER" for _, labs in data for lab in labs):
        raise SystemExit(f"{path} has no labeled VI or EN words yet.")
    return data


# Revision 3 keeps revision 2's method and changes only the training data: two label mistakes are
# corrected, and 136 real comments (labeled by hand) are added. Chosen before scoring test set D.
REAL_TRAIN = [os.path.join(os.path.dirname(TEST_B), "real", f) for f in ("pilot_marked.txt", "test_marked.txt")]
WRONG_VI = {"video", "online"}   # labeled VI in train_marked.txt, against data/LABELING.md


def revision3_data(train_data, shorthand=False):
    """Training data for revision 3 (or 4, with shorthand copies), or None if the real comments are not on this computer."""
    if not all(os.path.exists(p) for p in REAL_TRAIN):
        return None
    fixed = [(toks, ["EN" if t.lower() in WRONG_VI else lab for t, lab in zip(toks, labs)]) for toks, labs in train_data]
    for path in REAL_TRAIN:
        fixed += load_labeled(path)
    if shorthand:
        fixed += shorthand_copy(fixed)
    return fixed + no_accent_copy(fixed)


def rule_label(word):
    """Word-list rule, no training: tone mark, then common English word, then Vietnamese spelling."""
    w = word.lower()
    if strip_accents(w) != w:
        return "VI"
    if w in COMMON_EN:
        return "EN"
    return "VI" if VN_SYLLABLE.fullmatch(w) else "EN"


def xlmr_predict(train_data, sentences, model_name, epochs):
    """Fine-tune a multilingual model on the same training sentences and tag the test sentences."""
    try:
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer
    except ImportError:
        raise SystemExit("XLM-R needs extra packages: pip install -r requirements-compare.txt")
    torch.manual_seed(0)
    names = ["EN", "VI"]
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    def encode(batch):
        return tok([t for t, _ in batch], is_split_into_words=True, padding=True, truncation=True, return_tensors="pt")

    def first_pieces(enc, row):
        """Position of the first sub-word piece of each word."""
        seen = {}
        for pos, word in enumerate(enc.word_ids(row)):
            if word is not None:
                seen.setdefault(word, pos)
        return seen

    optim = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    order, rng = list(train_data), random.Random(0)
    model.train()
    for epoch in range(epochs):
        rng.shuffle(order)
        for start in range(0, len(order), 16):
            batch = order[start:start + 16]
            enc = encode(batch)
            target = torch.full(enc["input_ids"].shape, -100)
            for row, (_, labs) in enumerate(batch):
                for word, pos in first_pieces(enc, row).items():
                    target[row, pos] = names.index(labs[word])
            loss = model(**enc.to(device), labels=target.to(device)).loss
            loss.backward()
            optim.step()
            optim.zero_grad()
        print(f"  epoch {epoch + 1}/{epochs}, loss {loss.item():.3f}", file=sys.stderr)

    model.eval()
    start, out = time.perf_counter(), []
    with torch.no_grad():
        for toks in sentences:
            enc = encode([(toks, None)])
            best = model(**enc.to(device)).logits[0].argmax(-1).tolist()
            pieces = first_pieces(enc, 0)
            if len(pieces) != len(toks):
                raise SystemExit("A test sentence is too long, or has a word XLM-R cannot read: " + " ".join(toks))
            out.append([names[best[pieces[i]]] for i in range(len(toks))])
    return out, time.perf_counter() - start


def score(data, preds):
    """Accuracy, 95% interval from resampling whole sentences, and recall for each language."""
    per_sentence, hit, total = [], {"VI": 0, "EN": 0}, {"VI": 0, "EN": 0}
    for (_, labs), guess in zip(data, preds):
        pairs = [(g, p) for g, p in zip(labs, guess) if g != "OTHER"]
        if not pairs:
            continue
        per_sentence.append((sum(g == p for g, p in pairs), len(pairs)))
        for g, p in pairs:
            total[g] += 1
            hit[g] += g == p
    rng, runs = random.Random(0), []
    for _ in range(2000):
        sample = rng.choices(per_sentence, k=len(per_sentence))
        runs.append(sum(a for a, _ in sample) / sum(b for _, b in sample))
    runs.sort()
    recall = {k: hit[k] / total[k] if total[k] else None for k in total}
    return sum(hit.values()) / sum(total.values()), runs[50], runs[1949], recall


def main():
    ap = argparse.ArgumentParser(description="Compare the tagger with other methods on a labeled file.")
    ap.add_argument("file", nargs="?", default=TEST_B)
    ap.add_argument("--xlmr", action="store_true", help="also fine-tune and score a multilingual model")
    ap.add_argument("--model", default="FacebookAI/xlm-roberta-base")
    ap.add_argument("--epochs", type=int, default=5)
    args = ap.parse_args()
    if "canvec" in os.path.basename(args.file).lower():
        raise SystemExit("The CanVEC labels came from a tone-mark rule, so this comparison would be unfair there.")

    test = load_labeled(args.file)
    sentences = [t for t, _ in test]
    tr = load_marked(TRAIN)
    both = tr + no_accent_copy(tr)

    seen = {" ".join(t).lower() for t, _ in both}
    overlap = sum(" ".join(t).lower() in seen for t in sentences)
    if overlap:
        print(f"WARNING: {overlap} test sentences are also in the training data.")
    versions = [("Baseline", tr, False), ("Revision 1", both, False), ("Revision 2", both, True)]
    rev3 = revision3_data(tr)
    if rev3 and {" ".join(t).lower() for t, _ in rev3}.isdisjoint(" ".join(t).lower() for t in sentences):
        versions += [("Revision 3", rev3, True), ("Revision 4", revision3_data(tr, shorthand=True), True)]
    else:
        print("Revisions 3 and 4 left out: this file is part of their training data, or it is missing (run src/real_labels.py rebuild).")

    results = [("Always Vietnamese", [["VI"] * len(t) for t in sentences], None)]
    start = time.perf_counter()
    rule = [[rule_label(w) for w in t] for t in sentences]
    results.append(("Word-list rule", rule, time.perf_counter() - start))
    for name, data, lexicon in versions:
        model = train(data, use_lexicon=lexicon)
        start = time.perf_counter()
        preds = [list(model.predict(features(model, t))) for t in sentences]
        results.append((name, preds, time.perf_counter() - start))
    if args.xlmr:
        preds, secs = xlmr_predict(both, sentences, args.model, args.epochs)
        results.append(("XLM-R, fine-tuned", preds, secs))

    n = sum(lab != "OTHER" for _, labs in test for lab in labs)
    pct = lambda v: "    -" if v is None else f"{v:6.1%}"
    print(f"{os.path.relpath(args.file)}: {len(test)} sentences, {n} scored words\n")
    print(f"{'method':20}{'accuracy':>9}   {'95% interval':16}{'VI found':>9}{'EN found':>10}{'ms/sentence':>13}")
    for name, preds, secs in results:
        acc, lo, hi, rec = score(test, preds)
        ms = "-" if secs is None else f"{1000 * secs / len(test):.2f}"
        print(f"{name:20}{acc:>9.1%}   {lo:6.1%} - {hi:6.1%} {pct(rec['VI']):>9}{pct(rec['EN']):>10}{ms:>13}")
    if n < 1000:
        print("\nSmall test: treat close scores as a tie when their intervals overlap a lot.")


if __name__ == "__main__":
    main()
