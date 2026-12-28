# Vietnamese–English Code-Switching Tagger

A personal project by Nam Khanh Trinh that labels every word in a mixed Vietnamese-English sentence as **VI** or **EN**.

**Main result:** on 245 real Facebook comments it had never seen, Revision 3 labels 99.3% of words correctly and finds 93% of the English words.

**AI use:** Claude (generative AI) wrote most of the code and drafted the first training sentences. The author labeled the 381 real comments by hand and approved the label corrections Claude suggested.

```
Input:  hom nay minh co deadline nen phai rush lam
Output: hom/VI nay/VI minh/VI co/VI deadline/EN nen/VI phai/VI rush/EN lam/VI
```

## Run it
```bash
pip install -r requirements.txt
python src/tagger.py                              # baseline vs revised accuracy
python src/tagger.py "Tối nay đi ăn không mình hơi bored"   # tag a sentence
python src/canvec.py eval                         # test set A (CanVEC)
python src/evaluate_mine.py                       # test set B (no-accent chat sentences)
python src/compare.py                             # compare with simpler methods (add --xlmr for a pretrained model)
python src/real_labels.py rebuild                 # fetch the real comments and add the labels (needed for revisions 3 and 4)
python src/export_web.py                          # rebuild web/model.js after a change
jupyter notebook notebooks/codeswitch_tagger.ipynb          # full walkthrough
```

To see results in a browser, open `web/index.html`. It runs the model on your computer, so the text you type is not sent anywhere.

## How far to trust the scores
- **CanVEC labels are rule-made.** A tone-mark rule wrote them and the later check changed nothing, so they are not independent human labels.
- **CanVEC is not an unseen test for `revised2`.** Its common-word feature was added after looking at CanVEC errors, so 94.8% / 93.9% may be a little high.
- **Test set B is small and AI-drafted.** Claude drafted its 20 sentences as well as the training sentences, so 98.6% is probably too kind.
- **Real comments are the fairest test.** Test set D was labeled by hand and scored once, but only for revision 3. Revision 4 still needs a new labeled set. See `data/LABELING.md`.

## Data
- `data/train_marked.txt`: 155 training sentences. Words starting with `*` are English. Drafted with Claude (generative AI) and reviewed by the author.
- CanVEC sample (test set A): Nguyen & Bryant (2020), https://github.com/Bak3rLi/CanVEC. It is 99 utterances of real Vietnamese-English family conversation. Not included here: download `Sample_CanVEC_TEXT.txt` into `data/canvec/`, which is gitignored.
  - The sample has **no word-level language labels**, only a transcript. `python src/canvec.py prelabel` writes rule-based labels to `data/canvec/canvec_marked.txt`: a word with a tone mark is VI, a short list of unaccented Vietnamese words is VI, and everything else is EN. **A person still needs to label these words independently.** `python src/canvec.py eval` scores all three models.
  - Label decisions: proper nouns (Jimmy, BTS, Sydney…) and fillers (mhm, uh, ah, oh) are marked `~` (OTHER) and not scored. `[A:…]` anonymisation tags and `X` (unintelligible) are dropped. Loanwords inside Vietnamese (concert, video) count as EN.
- Real comments (test set C): UIT-VSMEC, public Facebook comments with names masked. Ho et al. (2019), *Emotion Recognition for Vietnamese Social Media Text*, PACLING 2019; copy at https://huggingface.co/datasets/ura-hcmut/UIT-VSMEC (CC BY-NC-SA 4.0, non-commercial). The comments are not included here, but the hand-made labels are, in `data/real_labels/`. Run `python src/real_labels.py rebuild` to download the comments and match them.
  - It picks sentences by a list of clear English words, so sentences whose only English is a look-alike (to, me) are missing.

### Test set C: 116 real comments (1,583 scored words)
Labeled by hand by Nam Khanh Trinh. Claude then pointed out 18 words that broke the labeling rules, and they were fixed before any model was run. Scored once.

| Method | Accuracy | English words found |
|---|---|---|
| Always Vietnamese | 90.6% | 0% |
| Word-list rule, no training | 97.8% | 92.6% |
| Baseline | 96.0% | 79.9% |
| Revision 1 | 97.3% | 75.8% |
| Revision 2 | 97.0% | 70.5% |

- In accuracy, the word-list rule and revisions 1 and 2 are too close to separate. The rule finds clearly more English words.
- 21 of the 44 English words revision 2 missed are "video". The training data had it once, labeled Vietnamese, which goes against the labeling rules.
- These errors have now been seen, so a version that fixes them needs a new test set.

### Test set D: 245 more real comments (3,403 scored words)
Labeled by hand by Nam Khanh Trinh; 54 words that broke the labeling rules were pointed out by Claude and fixed with approval before any model was run. Scored once.

Revision 3 uses revision 2's method. Only the training data changed: "video" and "online" are now labeled English, and 136 hand-labeled real comments (test set C plus 20 practice sentences) were added. This was fixed before scoring.

| Method | Accuracy (95% interval) | English words found | Of the words it called English, how many were |
|---|---|---|---|
| Always Vietnamese | 91.6% (90.9-92.2) | 0% | - |
| Word-list rule, no training | 97.4% (96.9-98.0) | 92.3% | 80% |
| Baseline | 96.2% (95.5-96.8) | 77.9% | not computed |
| Revision 1 | 97.2% (96.7-97.8) | 70.5% | not computed |
| Revision 2 | 96.6% (96.1-97.2) | 64.2% | 93% |
| **Revision 3** | **99.3% (99.0-99.5)** | **93.0%** | **99%** |

- Revision 3 finds about as many English words as the rule, with far fewer false alarms (mostly teencode and words typed without accents).
- It is weaker on new vocabulary. Of the 92 English words that are not in its real training comments, it found 72 and the rule found 90.
- Test sets C and D come from the same Facebook dataset and were picked with the same list of English words, so other kinds of text may score lower.
- The real comments are not in this repo. Run `python src/real_labels.py rebuild` before rebuilding revision 3. Because the real comments include words marked OTHER, revision 3 can also answer OTHER; that counts as wrong for a Vietnamese or English word.

### Revision 4: chat shorthand
Revision 3 labels "ns" (nói) English in "ns that la minh ko hieu assignment nay", because "ns" is not in its training data. Revision 4 adds copies of the training sentences with common words swapped for shorthand (nói → ns, không → ko).

| | Revision 3 | Revision 4 |
|---|---|---|
| Training comments, 5-fold cross-validation: accuracy / English found | 99.3% / 94.9% | 99.1% / 91.4% |
| Test set D: accuracy / English found | 99.3% / 93.0% | 99.3% / 92.3% (not an unseen test) |
| Test set B: accuracy | 98.6% | 98.6% (not an unseen test) |
| CanVEC, with / without accents (rule-made labels) | 93.4% / 93.1% | 92.2% / 91.9% |

- It gets "ns" right but finds slightly fewer English words, and now misses "night" in "sorry i was busy last night".
- It was made after seeing the results on test sets B and D, so **99.3% on unseen comments is Revision 3's result**. Revision 4 needs a new labeled set before it has a fair score.

## Progress log
| Date | What changed |
|---|---|
| 2026-11-09 | Baseline tagger + accent-stripping revision |
| 2026-11-09 | CanVEC loader (`src/canvec.py`) and first test-set A run: baseline 95.8% accented / 83.8% no-accent; revised 89.2% / 88.7% (592 scored words). The revision helps no-accent text but hurts accented text: it now calls short English words (a, it, that, but, to) VI. |
| 2026-11-09 | Revision 2 (`revised2`): added a `common_en` feature (Oxford English Corpus top-100 list plus be/do/have forms) because the training data has almost no English function words. CanVEC: 94.8% accented / 93.9% no-accent. Internal split: 97.7% / 98.2%. It is now the default for tagging single sentences. Still wrong: that, than, lot, view, and loanwords inside Vietnamese (video, eye contact). |
| 2026-11-16 | CanVEC labels checked word by word against the transcript (95 sentences, 592 scored words): 0 corrections, so the scores above stand. Added test set B (`data/test_mine.txt`, 20 no-accent chat sentences, 147 words) and `src/evaluate_mine.py`: baseline 81.6%, revised 98.6%, revised2 98.6%. Remaining errors: the (= thể), ns (= nói). |
| 2026-12-27 | **Correction:** the CanVEC labels are rule-made, and CanVEC was not an unseen test for `revised2`, so its scores are approximate (see "How far to trust the scores"). Added labeling rules (`data/LABELING.md`), a comparison script (`src/compare.py`) and a browser page (`web/`). On test set B a word-list rule with no training scores 88.4%, against 81.6% for the baseline and 98.6% for `revised2`. |
| 2026-12-27 | Picked 381 real mixed comments from UIT-VSMEC (20 practice, 361 test) and made a click-to-label page. Labels still to be done by a person. |
| 2026-12-27 | Labeled and scored 116 of the 361 test comments (test set C). The word-list rule finds more English than the models; "video" is labeled wrongly in the training data. |
| 2026-12-27 | Revision 3: corrected two training labels and added 136 hand-labeled real comments. On 245 unseen real comments (test set D): 99.3%, against 97.4% for the word-list rule and 96.6% for revision 2. |
| 2026-12-27 | Revision 4: added shorthand copies of the training sentences to fix "ns". Accuracy is about the same as revision 3, with slightly fewer English words found. No unseen test yet. |
| 2026-12-27 | Published the word labels for the 381 real comments in `data/real_labels/`, without the comments, and a script that matches them to the source dataset. |
