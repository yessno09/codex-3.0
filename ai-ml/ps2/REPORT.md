# PS2 Report: What Is Your Model Actually Hearing?

## 1. Approach
This is 3-way, 1-shot classification. Each episode gives one labelled support clip for each of three classes, and every query clip gets the label of the nearest support vector. Each clip is loaded at 16 kHz mono and converted to 20 MFCCs (n_fft 512, hop 160 samples, n_mels 40, which the PS does not specify). It is summarised as the mean of each coefficient over time. The baseline distance is Euclidean. The prediction function receives only feature vectors and support labels; query labels, filenames and background names are used only afterwards for scoring.

- Dataset: `spuraudioNips/SpurAudio-neurips-anonym`, revision `c010fc41dcc7f82bf432983d70f19d05fa0b09d5`
- Validation episodes: 30, seed 42. Test episodes: 30, seed 2026. Each episode has 3 matched and 3 changed queries, so each condition has 90 queries.
- The validation episodes drew on only 4 classes, 7 backgrounds and 60 distinct clips. The test episodes drew on 8 classes, 18 backgrounds and 160 distinct clips.
- Usable / skipped clips: validation 95 of 100 usable (5 skipped as empty or too short, under 0.25 s); test 298 of 298 usable (0 skipped). No files were unreadable or had unexpected names.
- Only 4 of the 5 usable validation classes were eligible for episodes (`keysdrop` has just one background with 2 or more usable clips). In validation, each class has one dominant background (80% to 93% of its clips) and only 2 to 4 clips in the others, so the changed-background queries come from very few distinct clips (45 in total). Test is more balanced: every class has 4 backgrounds with 2 or more clips, and the dominant background holds 40% to 50% of its clips.

## 2. Validation experiments (30 episodes, seed 42)
| Method | Matched (%) | Changed (%) | Gap (pts) | Hypothesis | Outcome |
|---|---:|---:|---:|---|---|
| Baseline: MFCC mean + Euclidean | 73.3 | 58.9 | 14.4 | | |
| Change 1: cosine distance | 72.2 | 62.2 | 10.0 | Cosine ignores vector length, so it should be less sensitive to loudness | Changed +3.3, matched -1.1: a small gain, within noise |
| Change 2: add MFCC std | 74.4 | 52.2 | 22.2 | Variation over time carries information the mean loses | Changed accuracy fell 6.7 points and the gap grew |
| Extra: add delta-mean | 73.3 | 58.9 | 14.4 | How the sound changes over time may help | Predictions identical to the baseline (see Q4) |
| Extra: z-scored mean | 66.7 | 51.1 | 15.6 | Standardising lets all coefficients contribute equally | Worse on both conditions |
| Combo: mean+std, z-scored, cosine | 75.6 | 66.7 | 8.9 | Combine the ideas above | Best changed accuracy (+7.8) and matched (+2.2) on validation |

Selection rule, fixed before looking at test: among methods whose validation matched accuracy is within 5 points of the baseline's, pick the highest changed accuracy. The z-scored method was excluded by this rule (matched accuracy fell 6.6 points). The **final method is the combo**.

## 3. Final test results (30 episodes, seed 2026; chance = 33.3%)
| Method | Matched accuracy (%) | Changed accuracy (%) | Gap (percentage points) |
|---|---:|---:|---:|
| Baseline: MFCC mean + Euclidean | 63.3 | 50.0 | 13.3 |
| Change 1: cosine distance | 60.0 | 52.2 | 7.8 |
| Change 2: add MFCC std | 64.4 | 50.0 | 14.4 |
| Final method (combo), chosen on validation | 72.2 | 47.8 | 24.4 |

Extras on test: delta-mean 63.3 / 50.0 / 13.3 (same as baseline); z-scored mean 58.9 / 53.3 / 5.6.

Rough uncertainty: the standard error over the 30 episodes is about 4 to 5 points for every accuracy above. The paired bootstrap 95% interval for "combo minus baseline" on test is -14.4 to +10.0 points for changed accuracy and 0.0 to +18.9 for matched accuracy. Both are wide.

Figures: `ps2_outputs/figures/accuracy_test.png`, `ps2_outputs/figures/confusion_matrix_final_changed.png`, `ps2_outputs/figures/waveform_and_logmel.png`

![Test accuracy](ps2_outputs/figures/accuracy_test.png)

![Confusion matrix](ps2_outputs/figures/confusion_matrix_final_changed.png)

![Waveform and log-mel spectrogram](ps2_outputs/figures/waveform_and_logmel.png)

**Result in one sentence:** the method chosen on validation did not improve changed-background accuracy on test (47.8% versus 50.0% for the baseline). It improved matched accuracy, so its gap widened rather than shrank.

## 4. Inspected examples (final method, test, changed-background queries)
| # | True | Predicted | Support background | Query background | What I heard |
|---|---|---|---|---|---|
| 1 | blender | chainsaw | alarm_bell_ringing | frying | In the support clip the alarm bell rings at intervals over the blender. In the query clip I cannot clearly hear the blender. The clip is dominated by a continuous noise that sounds like a running sink tap or a mechanical machine (the label says frying, but I think that is less likely). A steady mechanical noise like this could resemble a chainsaw. |
| 2 | phone | chainsaw | door_wood_knock+knock | insects | The support clip matches its label (phone with door knocking). The query clip sounds like bees or buzzing insects mixed with the phone and an alarm-bell-like sound. Because the clip is dominated by a continuous buzzing texture, it could plausibly sit closer to the chainsaw's buzzy sound than to the ringing phone in the support clip. |
| 3 | chainsaw (correct) | chainsaw | rain | wind | The support clip sounds like a machine (not clearly a chainsaw) with rain, as labelled. The query clip sounds almost entirely like a grass cutter or wood sawing, with only faint wind in the background, so the machine noise dominates. A chainsaw-like sound this prominent is likely to land near the chainsaw support, so this correct prediction probably reflects a strong, easy foreground and not robustness to the background change. |




## 5. Questions

**1. What audio information did the feature vector retain, and what did it discard?**
The baseline keeps the average spectral shape (timbre) of the whole clip in 20 numbers. It discards timing and order (a short click and a long steady tone can have the same mean), how much the sound varies over time, fine frequency detail (MFCCs smooth the spectrum), and the split between foreground and background. The mean is taken over the whole mixture, so both sounds are blended into one vector, and a short event such as a cough or sneeze is diluted by the background around it.

**2. What changed between matched and changed-background evaluation?**
The support clips and classes were the same in both conditions. Only the query's background relative to its class's support changed: a matched query shares the support's background and a changed query has a different one. They are different recordings, not the same foreground with its background swapped.

**3. What evidence suggests background sensitivity, and what does it fail to establish?**
The baseline scored 73.3% matched and 58.9% changed on validation (gap 14.4 points) and 63.3% matched and 50.0% changed on test (gap 13.3 points). The gap points the same way in both splits, and the paired bootstrap interval of the gap over episodes was about 3 to 27 points on validation and 3 to 23 points on test, so it does not include zero. Both conditions stay above chance (33.3%), so the model is using some information about the sounds. This suggests that accuracy drops when the query's background differs from its support's background.

It does not establish that the model ignored the foreground. The matched and changed queries are different recordings, so the changed clips may simply be harder (a louder background or a quieter foreground). One support clip per class may be unrepresentative. A changed background may resemble another class's sound; in the inspected examples the wrong prediction was often chainsaw, a broadband noisy sound that other noisy backgrounds may resemble. The mean-MFCC vector blends foreground and background, so we cannot tell which one the distances follow. The episodes also reuse a small pool of recordings (60 distinct clips on validation, 160 on test) with no source-recording IDs, so the 30 episodes are not independent, and the intervals above probably understate the real uncertainty.

**4. Which change helped most, and which did not? Why might that be?**
On validation the combination of std features, z-scoring and cosine distance helped most (changed 58.9% to 66.7%, gap 14.4 to 8.9). On test it did not hold: changed accuracy was 47.8% against 50.0% for the baseline, and the gap grew to 24.4 points. The validation improvement (+7.8, interval -3.3 to +17.8) and the test change (-2.2, interval -14.4 to +10.0) both include zero, so the honest conclusion is that this method was not shown to improve robustness. The likely reason is that it was selected on a thin validation pool (4 classes, 60 distinct clips), so part of the advantage was probably chance, and each query is worth about 1.1 points.

Individually:
- **Cosine distance** was the most consistent single change. It lowered the gap on both splits (14.4 to 10.0 on validation, 13.3 to 7.8 on test) and raised changed accuracy slightly on both (+3.3, +2.2), though it cost a little matched accuracy on test (-3.3). Ignoring vector length makes the comparison less sensitive to loudness, but the effects are within noise.
- **Adding MFCC standard deviations** did not help changed accuracy on either split (validation 52.2%, test 50.0%). With one support clip per class, doubling the features to 40 adds more noise than signal, and the variation over time in a mixture is partly the background's own variation.
- **z-scoring** raised changed accuracy on test (53.3%) but lowered it on validation (51.1%), so it is not reliable. The unscaled Euclidean distance is dominated by coefficient 0, whose spread across clips is about 70 against about 2 to 3 for the highest coefficients, so scaling does change which sounds look close.
- **Delta-MFCC** gave predictions identical to the baseline. The mean of a delta over time is close to zero (typical size 0.06 against means up to about 185), so these 20 extra numbers did not influence any distance. It was a poor choice of summary: the standard deviation or mean absolute value of the deltas would have carried information.

**5. If this model were used in a new room, what would you test before trusting it?**
I would not trust it from these numbers alone. First I would collect labelled recordings in that room, with its own noise, echo and microphone, and repeat the matched-versus-changed test with several support examples per class instead of one. Then I would check:
1. Accuracy against chance (33.3%) per class, since here some classes (sneezing, coughing, phone) were far worse than others (chainsaw), and chainsaw was predicted more often than it occurred.
2. Different background types and loudness levels, including very quiet and very loud ones, since the foreground-to-background ratio matters.
3. Support recorded in one place and queries recorded in another, which is the realistic case.
4. Reverberation and microphone differences, since MFCCs describe spectral shape, which both change.
5. Sounds that are not in the support set, because the model always picks one of three labels, even for an unfamiliar sound.

I would trust it only if accuracy stayed clearly above chance across these checks, and I would report each condition separately instead of one average.

## 6. Limitations
The 30 episodes reuse a small pool of recordings, so they are not 30 independent datasets. The published CSVs have no source-recording IDs, so different mixture filenames do not prove their sources are independent. Validation is tiny (100 clips, 95 usable, 4 eligible classes, with changed-query pools of only 2 to 4 clips per class), which makes model selection on it fragile; the test split is about three times larger (298 clips, 8 classes) and more balanced. There are 90 queries per condition, so differences of a few points are within noise. Standard errors and bootstrap intervals here treat episodes as independent, which they are not. The optional CNN extension was not attempted.
