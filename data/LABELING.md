# Labeling rules (draft 1)

These rules are a draft until we have tried them on 20 real sentences.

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
1. Collect sentences in `data/real/raw.txt`, exactly as typed. Get permission and remove names. The folder is gitignored.
2. Label without running the tagger first, because its guesses can influence you.
3. Use the first 20 only to test these rules (`data/real/pilot_marked.txt`).
4. Label a separate set of a few hundred as `data/real/test_marked.txt`. If possible, have a second person label part of it and compare.
5. Score that set once, at the end. If we change the model after seeing its errors, it is no longer an unseen test.
