# Vietnamese–English Code-Switching Tagger

CAI 1000 Capstone Project. Labels every word in a mixed Vietnamese-English sentence as **VI** or **EN**.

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
python src/export_web.py                          # rebuild web/model.js after a change
jupyter notebook notebooks/codeswitch_tagger.ipynb          # full walkthrough
```

To see results in a browser, open `web/index.html`. It runs the model on your computer, so the text you type is not sent anywhere.

## How far to trust the scores
- **CanVEC labels are rule-made.** A tone-mark rule wrote them and the later check changed nothing, so they are not independent human labels.
- **CanVEC is not an unseen test for `revised2`.** We added its common-word feature after looking at CanVEC errors, so 94.8% / 93.9% may be a little high.
- **Test set B is small and AI-drafted.** Claude drafted its 20 sentences as well as the training sentences, so 98.6% is probably too kind.
- **Next step:** a few hundred real sentences labeled by a person and scored once. See `data/LABELING.md`.

## Data
- `data/train_marked.txt`: 155 training sentences. Words starting with `*` are English. Drafted with Claude (generative AI) and reviewed by the author.
- CanVEC sample (test set A): Nguyen & Bryant (2020), https://github.com/Bak3rLi/CanVEC. It is 99 utterances of real Vietnamese-English family conversation. Not included here: download `Sample_CanVEC_TEXT.txt` into `data/canvec/`, which is gitignored.
  - The sample has **no word-level language labels**, only a transcript. `python src/canvec.py prelabel` writes rule-based labels to `data/canvec/canvec_marked.txt`: a word with a tone mark is VI, a short list of unaccented Vietnamese words is VI, and everything else is EN. **A person still needs to label these words independently.** `python src/canvec.py eval` scores all three models.
  - Label decisions: proper nouns (Jimmy, BTS, Sydney…) and fillers (mhm, uh, ah, oh) are marked `~` (OTHER) and not scored. `[A:…]` anonymisation tags and `X` (unintelligible) are dropped. Loanwords inside Vietnamese (concert, video) count as EN.

## Progress log
| Date | What changed |
|---|---|
| 2026-11-09 | Baseline tagger + accent-stripping revision |
| 2026-11-09 | CanVEC loader (`src/canvec.py`) and first test-set A run: baseline 95.8% accented / 83.8% no-accent; revised 89.2% / 88.7% (592 scored words). The revision helps no-accent text but hurts accented text: it now calls short English words (a, it, that, but, to) VI. |
| 2026-11-09 | Revision 2 (`revised2`): added a `common_en` feature (Oxford English Corpus top-100 list plus be/do/have forms) because the training data has almost no English function words. CanVEC: 94.8% accented / 93.9% no-accent. Internal split: 97.7% / 98.2%. It is now the default for tagging single sentences. Still wrong: that, than, lot, view, and loanwords inside Vietnamese (video, eye contact). |
| 2026-11-16 | CanVEC labels checked word by word against the transcript (95 sentences, 592 scored words): 0 corrections, so the scores above stand. Added test set B (`data/test_mine.txt`, 20 no-accent chat sentences, 147 words) and `src/evaluate_mine.py`: baseline 81.6%, revised 98.6%, revised2 98.6%. Remaining errors: the (= thể), ns (= nói). |
| 2026-12-27 | **Correction:** the CanVEC labels are rule-made, and CanVEC was not an unseen test for `revised2`, so its scores are approximate (see "How far to trust the scores"). Added labeling rules (`data/LABELING.md`), a comparison script (`src/compare.py`) and a browser page (`web/`). On test set B a word-list rule with no training scores 88.4%, against 81.6% for the baseline and 98.6% for `revised2`. |
