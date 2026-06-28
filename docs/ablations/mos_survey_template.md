# Mean Opinion Score (MOS) Survey Template — TTS Naturalness Evaluation

A lightweight protocol for getting a defensible naturalness number for the TTS component, without needing a large-scale crowdsourced study.

## Setup

1. **Held-out sentences:** pick 20-30 sentences your TTS model has never seen during training (not from the training transcript list). Mix sentence lengths and include a few with numbers/abbreviations to stress-test the text frontend.
2. **Synthesize:** run each sentence through `tts/scripts/synthesize.py` and save the output wavs.
3. **Raters:** 5-15 people, ideally not all engineers who already know which clips are synthetic (reduces bias). More raters = tighter confidence interval, but even 5 gives a directionally useful number.
4. **Reference anchor (recommended):** include 2-3 real human recordings of similar sentences, unlabeled and mixed into the same set, so raters have a "5" reference point and you can sanity-check rater attentiveness.

## Rating scale (standard 5-point MOS)

| Score | Label |
|---|---|
| 5 | Excellent — completely natural |
| 4 | Good — mostly natural, minor artifacts |
| 3 | Fair — noticeably synthetic but intelligible |
| 2 | Poor — distracting artifacts, effortful to understand |
| 1 | Bad — unintelligible or severely distorted |

## Collection (minimal version — a spreadsheet works fine)

```
| clip_id | rater_1 | rater_2 | rater_3 | rater_4 | rater_5 | mean |
|---------|---------|---------|---------|---------|---------|------|
| clip_01 |    4    |    3    |    4    |    5    |    4    | 4.0  |
| clip_02 |    ...  |         |         |         |         |      |
```

## Reporting

Report:
- **Mean MOS ± standard deviation** across all clips and raters
- **95% confidence interval** if n is large enough to be meaningful (rough rule of thumb: need ~20+ ratings per condition for a CI that's not embarrassingly wide)
- Number of raters and number of clips (both matter — 5 raters × 30 clips ≠ 30 raters × 5 clips in terms of what you can claim)

## What NOT to do

- Don't report MOS from fewer than ~10 total ratings as a precise number — say "informal MOS pilot, n=X" instead
- Don't cherry-pick the best-sounding clips for the survey
- Don't compare your MOS directly to a paper's reported MOS unless protocols match closely (rater pool, sentence set, and anchor points all affect the absolute number — relative comparisons within your own study are more trustworthy than cross-study comparisons)
