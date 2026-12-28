# Word-level language labels for 381 Vietnamese-English comments

Each word in 381 real Facebook comments is labeled Vietnamese, English or other. **Only the labels are here, not the comments.** The comments are in UIT-VSMEC, and each label row says which comment it belongs to.

| File | Sentences | Contents |
|---|---|---|
| `train.jsonl` | 136 | 20 practice sentences and test set C (116); used to train revisions 3 and 4 |
| `test.jsonl` | 245 | Test set D |

In total: 4,802 VI, 460 EN and 196 OTHER words.

## Fields
- `source_file`, `source_row`: the comment's file and row in [ura-hcmut/UIT-VSMEC](https://huggingface.co/datasets/ura-hcmut/UIT-VSMEC), revision `ab642b1`. Row 0 is the first comment after the header.
- `set`: `practice`, `C` or `D`.
- `labels`: one label for each space-separated piece of the comment. `VI`, `EN`, `OTHER` (names, brands, numbers, laughter, ok), or `-` for punctuation and emoji.

## Get the comments with the labels
```bash
git clone https://github.com/Kaiserxr/Codeswitch-vn
cd Codeswitch-vn
pip install -r requirements.txt
python src/real_labels.py rebuild
```
This downloads the comments and writes them with the labels to `data/real/`.

## How the labels were made
Nam Khanh Trinh labeled every word by hand. Claude (generative AI) then pointed out 80 words that broke the labeling rules, and the author approved the corrections. Sets C and D were corrected before any model was run on them. The rules are in [LABELING.md](https://github.com/Kaiserxr/Codeswitch-vn/blob/main/data/LABELING.md).

## Limits
- One person labeled the data, so there is no agreement score between labelers.
- The comments were picked with a list of clear English words. Sentences whose only English is a look-alike (to, me) are missing.
- They all come from one Facebook dataset. Many contain swearing and insults.

## License and credit
CC BY-NC-SA 4.0 (non-commercial), the same license as the copy of the source dataset. Please also cite the source: Ho et al. (2019), *Emotion Recognition for Vietnamese Social Media Text*, PACLING 2019.
