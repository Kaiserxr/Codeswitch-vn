"""Share the hand-made labels for the real comments without sharing the comments.

    python src/real_labels.py rebuild [folder]   fetch the comments, match the labels, write the marked files
    python src/real_labels.py export             write data/real_labels/ from data/real/ (author only)

The comments are from UIT-VSMEC (Ho et al., 2019). `rebuild` downloads them (about 0.6 MB) from
https://huggingface.co/datasets/ura-hcmut/UIT-VSMEC. The default folder is data/real, and files that
already exist are never overwritten.
"""
import csv, json, os, re, sys, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tagger import normalize

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
LABELS = os.path.join(DATA, "real_labels")
REVISION = "ab642b189eff31fdb781cca7c4c34dee3ee0f1de"
URL = "https://huggingface.co/datasets/ura-hcmut/UIT-VSMEC/resolve/" + REVISION + "/"
SPLITS = ("train", "validation", "test")
SETS = {"practice": "pilot_marked.txt", "C": "test_marked.txt", "D": "test2_marked.txt"}
MARK = {"VI": "", "EN": "*", "OTHER": "~", "-": ""}


def is_word(token):
    return re.search(r"\w", token) is not None


def clean(token):
    """Drop characters that would be read as a mark, as label_page.html does."""
    return re.sub(r"^[*~?#]+", "", token) if is_word(token) else token.lstrip("#")


def read_source(folder):
    """{(split, row): sentence split on spaces}. Row 0 is the first comment after the header."""
    os.makedirs(folder, exist_ok=True)
    rows = {}
    for split in SPLITS:
        path = os.path.join(folder, split + ".csv")
        if not os.path.exists(path):
            print("downloading", split + ".csv")
            with urllib.request.urlopen(URL + split + ".csv", timeout=60) as r:
                content = r.read()
            with open(path, "wb") as f:
                f.write(content)
        with open(path, encoding="utf-8-sig", newline="") as f:
            for i, row in enumerate(csv.DictReader(f)):
                rows[split, i] = normalize(row["Sentence"]).split()
    return rows


def read_marked(path):
    with open(path, encoding="utf-8-sig") as f:
        return [normalize(line).split() for line in f if line.strip() and not line.startswith("# ")]


def export():
    where = {}
    for key, tokens in read_source(os.path.join(DATA, "real", "source")).items():
        where.setdefault(" ".join(t for t in map(clean, tokens) if t), key)
    out = {"train": [], "test": []}
    for name, file in SETS.items():
        for marked in read_marked(os.path.join(DATA, "real", file)):
            labels = []
            for t in marked:
                if t[0] == "?" and is_word(t):
                    raise SystemExit(f"{file}: '{t}' is undecided")
                labels.append({"*": "EN", "~": "OTHER"}.get(t[0], "VI") if is_word(t) else "-")
            split, row = where[" ".join(clean(t) for t in marked)]
            out["test" if name == "D" else "train"].append(
                {"source_file": split + ".csv", "source_row": row, "set": name, "labels": labels})
    os.makedirs(LABELS, exist_ok=True)
    for part, items in out.items():
        with open(os.path.join(LABELS, part + ".jsonl"), "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(x) + "\n" for x in items)
        print(f"{part}.jsonl: {len(items)} sentences")


def rebuild(folder):
    source = read_source(os.path.join(folder, "source"))
    lines = {name: [] for name in SETS}
    for part in ("train", "test"):
        with open(os.path.join(LABELS, part + ".jsonl"), encoding="utf-8") as f:
            for item in map(json.loads, f):
                tokens = [t for t in map(clean, source[item["source_file"][:-4], item["source_row"]]) if t]
                if len(tokens) != len(item["labels"]):
                    raise SystemExit(f"{item['source_file']} row {item['source_row']} does not match its labels")
                lines[item["set"]].append(" ".join(MARK[lab] + t for t, lab in zip(tokens, item["labels"])))
    for name, file in SETS.items():
        path = os.path.join(folder, file)
        if os.path.exists(path):
            print("kept existing", file)
            continue
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("# Rebuilt by src/real_labels.py\n" + "\n".join(lines[name]) + "\n")
        print(f"wrote {file}: {len(lines[name])} sentences")


if __name__ == "__main__":
    if sys.argv[1:] == ["export"]:
        export()
    elif sys.argv[1:2] == ["rebuild"] and len(sys.argv) <= 3:
        rebuild(sys.argv[2] if len(sys.argv) == 3 else os.path.join(DATA, "real"))
    else:
        raise SystemExit(__doc__)
