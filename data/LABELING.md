# Labeling rules (draft 1)

These rules were tried on 20 real sentences first, then used for the 361 test sentences.

## Marks
One sentence per line. Put the mark directly in front of the word.

| Mark | Label | Example |
|---|---|---|
| none | VI | `mai` |
| `*` | EN | `*deadline` |
| `~` | OTHER, not scored | `~ok` |
| `?` | Undecided. Settle it before scoring; `compare.py` refuses files that still have one | `?game` |

## What gets which label
| Case | Label |
|---|---|
| Vietnamese words, with or without accents, and teencode (ko, dc, ns) | VI |
| English words, including slang (lol, btw) | EN |
| English spelling used inside Vietnamese (video, email) | EN |
| Vietnamese spelling of a loanword (cà phê, ô kê) | VI |
| ok, names, brands, numbers, emoji, haha | OTHER |

Label by meaning in the sentence, not by looks: `me` is VI in "me minh noi" (mẹ) and EN in "tell me".

## Order of work
The sentences are public Facebook comments from UIT-VSMEC (see the README). `python src/make_real_set.py` picks the mixed ones and makes two labeling pages in `data/real/`, which is gitignored.

1. Open `data/real/label_pilot.html` (20 practice sentences), click the words that are not Vietnamese, then download the labels. Use these only to test the rules above.
2. Open `data/real/label_test.html` (361 sentences) and do the same. Your progress is saved in the browser. If possible, have a second person label part of it and compare.
3. Do not run the tagger on these sentences first, because its guesses can influence you.
4. Put the downloaded files in `data/real/` and score the test set once: `python src/compare.py data/real/test_marked.txt`. If the model changes after its errors are seen, it is no longer an unseen test.
