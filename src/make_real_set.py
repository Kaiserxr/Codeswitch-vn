"""Pick real mixed sentences from UIT-VSMEC (public Facebook comments) and make labeling pages.

    python src/make_real_set.py

Reads  data/real/source/{train,validation,test}.csv
       (https://huggingface.co/datasets/ura-hcmut/UIT-VSMEC, CC BY-NC-SA 4.0; Ho et al., 2019)
Writes data/real/pilot_raw.txt (20 practice sentences), data/real/test_raw.txt (the rest) and one
       labeling page for each. data/real/ is gitignored: do not commit these comments.

A sentence is picked when it has at least one word from ENGLISH below. Claude chose that list by
reading the dataset's unaccented words, without running the tagger. So the set leans towards
clear English words, and sentences whose only English is a look-alike such as "to" or "me" are missing.
"""
import csv, json, os, random, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tagger import normalize

REAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "real")
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "label_page.html")
PRACTICE = 20
ENGLISH = set("""
add admin and app auto ava avatar babe banking block blood bonus boss boxing bro buff camera careful
cast check checkin clone code coffee combo content cool copy couple crazy crush cute damage deep
double drama edit every everywhere excited fail fake family fan fanpage feed fine fire first follow
free full game gang gap gay good goodbye group guitar gym hack hello honey hotel icon idiots idol
input inter internet laptop lead level link list live logic mall manga marketing mini mobile mood
never next note online page pass phone photoshop pizza post power probation protein rank real replay
rep romantic run sad sale say share ship shipper shop showbiz sing single skill skin smart song
stream style tag taxi team tech teen the time toilet top topic trailer troll uncrush undercut unlike
video view vlog vote where why wow yep you youtuber
""".split())


def main():
    rows = []
    for name in ("train", "validation", "test"):
        with open(os.path.join(REAL, "source", name + ".csv"), encoding="utf-8-sig", newline="") as f:
            rows += [" ".join(normalize(r["Sentence"]).split()) for r in csv.DictReader(f)]

    picked, seen = [], set()
    for s in rows:
        words = re.findall(r"[^\W\d_]+", s.lower())
        private = "@" in s or "http" in s or re.search(r"\d[\d .-]{7,}\d", s)
        key = " ".join(words)
        if ENGLISH & set(words) and 4 <= len(words) <= 30 and not private and key not in seen:
            seen.add(key)
            picked.append(s)
    random.Random(2026).shuffle(picked)

    with open(PAGE, encoding="utf-8") as f:
        page = f.read()
    for raw, marked, part in [("pilot_raw.txt", "pilot_marked.txt", picked[:PRACTICE]),
                              ("test_raw.txt", "test_marked.txt", picked[PRACTICE:])]:
        with open(os.path.join(REAL, raw), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(part) + "\n")
        data = json.dumps({"file": marked, "sentences": part}, ensure_ascii=False).replace("<", "\\u003c")
        out = "label_" + marked.replace("_marked.txt", ".html")
        with open(os.path.join(REAL, out), "w", encoding="utf-8", newline="\n") as f:
            f.write(page.replace("/*DATA*/null", data))
        print(f"{len(part)} sentences -> data/real/{raw} and data/real/{out}")


if __name__ == "__main__":
    main()
