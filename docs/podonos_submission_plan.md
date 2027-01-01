# Podonos submission: how the model and threshold are chosen

Written on 16 December 2026, **before** any v2 result exists. The git history of this file is the
record that the rule came first and was not adjusted after seeing scores.

## What can and cannot be known before submitting

- The Podonos labels are private. Only Podonos can measure our accuracy; every number we quote
  before their reply is an estimate and is labelled as one.
- Estimates for v1 (`experiments/ssl_cm/v1/`): about 94 % studio, about 95 % narrowband 8 kHz,
  about 89 % (at most 93.8 %) wideband 16 kHz. They combine the real-half proxy
  (`podonos_real_proxy*/summary.json`: public LJ Speech, VCTK and LibriTTS clips called real at
  the threshold) with the share of Podonos clips we call fake. They assume the Podonos real
  clips behave like those public originals after our channel simulation, which lacks AMR-NB,
  G.729, EVS and AMR-WB.

## Rules that protect the result

1. No Podonos clip, and no clip of VCTK, LJ Speech or LibriTTS, is used to train a model or to
   choose a threshold. The public corpora are used only to measure (the real-half proxy).
2. The threshold of a model is chosen by one fixed rule: the logit that minimises the mean of
   the balanced error on In-the-Wild and on the Indian test (both held out). v1: 6.25
   (`experiments/ssl_cm/v1/threshold.json`, committed before Podonos scoring).
3. Statistics of the unlabelled Podonos clips (for example the share called fake) are not used
   to choose between models or thresholds.

## Choosing between v1 and v2

v2 is submitted instead of v1 only if, with each model at its own threshold from rule 2, all
three hold; otherwise v1 is submitted:

1. In-the-Wild balanced error of v2 is lower than v1's (v1: 3.78 %).
2. Indian-test balanced error of v2 is at most 0.5 points above v1's (v1: 1.78 %).
3. On the real-half proxy, v2 calls at least as many real clips real as v1, pooled over the
   studio, 8 kHz and 16 kHz versions (v1: 94.6 %, 94.3 %, 94.7 %).

## Before sending

- One `predictions.csv` per track (`dataset`, `dataset_8k_nb`, `dataset_16k_wb`): 4,524 rows,
  columns `filename,label,latency_ms,audio_duration_sec`, labels `real`/`fake` from
  logit > threshold, every file of the track present once.
- Email to dfd-submission@podonos.com by 20 December 2026, sent by Manav Doshi.

## January 2027 round: v3

Added on 22 December 2026, **before** v3 is trained and before any model is scored on the new
clean-English set. The December rules above and their results stay as they are.

Why it changes: v2 missed condition 3. It called real 84.0 % of the real-half proxy, pooled (v1:
94.5 %). The December threshold rule only saw In-the-Wild and the Indian test, neither of which
is clean studio-like English, so nothing in it penalised false alarms there.

**Threshold.** The logit, on the same 0.25 grid, that minimises the mean of three terms:

1. balanced error on In-the-Wild;
2. balanced error on the Indian test;
3. balanced error on clean English: false alarms on real Hi-Fi TTS clips (dev and test, up to 40
   per reader, 9 readers) averaged with the misses on the In-the-Wild fakes.

Hi-Fi TTS is audiobook speech from LibriVox, like LibriTTS, but none of its 10 readers is in
LibriTTS train-clean-360 (the Podonos source), test-clean or test-other (our proxy); checked by
reader id. Reader 92 is left out because a Piper voice made from them is a v3 training fake.
Hi-Fi TTS is not used for training. Rule 1 holds: no VCTK, LJ Speech or LibriTTS clip and no
Podonos clip is used to train or to choose a threshold.

**v3 or v1.** Both models get a threshold from this January rule. v3 is submitted only if the
same three conditions hold (In-the-Wild balanced error lower than v1's; Indian at most 0.5
points above v1's; real-half proxy, pooled over the three versions, at least v1's). Otherwise v1
stays the submitted model.

    python scripts/ssl_cm_decide.py threshold --rule jan --run v3
    python scripts/ssl_cm_decide.py compare --rule jan --old v1 --new v3

**Known limits.** The proxy still lacks AMR, G.729 and EVS. v3 trains with AMR-NB, AMR-WB and
G.729, but not EVS, for which there is no packaged encoder.

**Result (22 December 2026): v1 stays.** Both at their January thresholds:

| | v1 (7.75) | v3 (2.0) | v3 passes |
|---|---|---|---|
| In-the-Wild balanced error | 3.51 % | 6.79 % | no |
| Indian balanced error | 3.42 % | 0.16 % | yes |
| Real-half proxy called real, pooled | 97.79 % | 77.01 % | no |

v3 is better on the Indian test but calls clean real English fake: at its threshold only 47.5 %
of the Hi-Fi TTS clips are called real (v1: 84.2 %). In-the-Wild EER: v1 3.12 %, v3 6.67 %.
The cause is not established. Files: `experiments/ssl_cm/decision_v1_vs_v3_jan.json`.

### v4 (fixed on 22-23 December 2026, before v4 is trained)

**What the v3 errors showed** (`experiments/ssl_cm/short_clip_test/`): short real clips are called
fake far more often than long ones, by v1 too. Cutting the same recordings from 4 s to 1.2 s and
repeating them to 4 s, as we score short clips, raised false alarms from 0 to 40 % (v1) and from 20
to 90 % (v3). Training clips were all at least 1.5 s. Half of the Podonos clips are 4 s or shorter.
v3 also calls some long clean clips fake; silent pauses may add to it (24 clips: 12 to 33 %).

**Changes in v4** (`research/training/ssl_cm.py`; everything else as v3):

1. half of the training clips, real and fake alike, are cut to 0.8-4 s and repeated to 4 s;
2. a tenth of them, real and fake alike, get digitally silent pauses;
3. clean studio English is added, real only: EARS (107 speakers, CC BY-NC 4.0), Expresso (CC BY-NC
   4.0) and Jenny (free with attribution). None is a Podonos source or in one of our tests.

**v4 or v1.** The January threshold rule and its three conditions, unchanged, plus a fourth:

4. on clips of at most 2 s (`experiments/ssl_cm/short_clips.tsv`: 134 real clean-English and 181
   fake In-the-Wild clips), v4's balanced error is lower than v1's (27.15 % at its January
   threshold; v3: 50.20 %).

v4 is submitted only if all four hold; otherwise v1 stays.

    python scripts/ssl_cm_decide.py threshold --rule jan --run v4
    python scripts/ssl_cm_decide.py compare --rule jan --short --old v1 --new v4

**Known limit.** These test sets have now guided the design of v4, so its numbers on them will be
somewhat optimistic. The Podonos labels stay hidden and unused.

**Result (23 December 2026): v1 stays.** v4 fails three of the four conditions. Both at their
January thresholds:

| | v1 (7.75) | v4 (1.0) | v4 passes |
|---|---|---|---|
| In-the-Wild balanced error | 3.51 % | 4.48 % | no |
| Indian balanced error | 3.42 % | 0.13 % | yes |
| Real-half proxy called real, pooled | 97.79 % | 97.16 % | no |
| Short clips, balanced error | 27.15 % | 31.85 % | no |

v4 repairs most of what went wrong in v3 (clean English called real 81.1 %, v3 47.5 %, v1 84.2 %)
but does not beat v1. Without a threshold, In-the-Wild EER is 2.71 % (v1 3.12 %) and short-clip EER
30.49 % (v1 23.82 %). The In-the-Wild gap is within noise: v4 minus v1 is -0.5 to +3.3 points (95 %
bootstrap over speakers). On short clips v4 calls as many real clips fake as v1 (41.0 %) and misses
more fakes (22.7 % against 13.3 %), so training on short pieces did not fix them.

The Indian set no longer separates good models: v1 and v4 both have 0 % EER on it. Its real clips are
all FLEURS and its fakes all MLAAD, and training used other parts of both, so recording differences
may help the models there. It should not be quoted as accuracy on Indian calls.

Exploratory, not part of the rule: averaging v1 and v4 (each logit divided by its standard deviation)
gives In-the-Wild balanced error 2.96 %, but short clips 29.76 % and the proxy 97.3 %, both worse than
v1, so it is not adopted. Files: `experiments/ssl_cm/decision_v1_vs_v4_jan.json`.

## Official result of the December round (v1), received 24 December 2026

| Track | Accuracy | F1 | Real called fake (FPR) | Fake called real (FNR) |
|---|---|---|---|---|
| Studio | 86.23 % | 0.864 | 15.12 % | 12.42 % |
| Wideband 16 kHz | 84.55 % | 0.854 | 21.62 % | 9.28 % |
| Narrowband 8 kHz | 79.40 % | 0.796 | 21.35 % | 19.85 % |

Our estimates (about 94 %, 89 % and 95 %) were too high. The real-half proxy called about 5 % of
real clips fake; Podonos measured 15 to 22 %. The proxy is therefore too easy and is not a forecast.

**A scoring bug, found the same day.** transformers 5 (training, on Kaggle) reports the last hidden
state before the encoder's final layer norm; transformers 4.57 (all our scoring, and the
submission) after it. So every run was scored with one of its 25 layers scaled differently from
training. The final norm's weights are identical in v1 to v4, which confirms training never used
it. `build_model` now removes that norm, so both versions agree. How much accuracy the bug cost is
measured on our own sets; on Podonos it cannot be known without a new submission. Earlier scores
under `experiments/ssl_cm/v1` to `v4` are kept as they were and all contain the bug.

### v5 (fixed on 24 December 2026, before v5 is trained)

**Changes** (`research/training/ssl_cm.py`, stage `kaggle-train5`; data and everything else as v4):

1. backbone: the first 30 of the 48 layers of XLS-R 1B (about 590M weights; v1 to v4: 315M). All 48
   do not fit a free 16 GB GPU while training. That 30 is a good place to cut is not tested;
2. short clips are heard at their own length (padded and masked) in training and scoring, instead
   of repeated to 4 s, and pieces go down to 0.5 s (v4: 0.8 s);
3. two GPUs, 8 clips each, so the batch stays 16; up to 20,000 steps, fewer if time runs out.

**v5 or v1.** v1 is first scored again without the bug, as run `v1_fixed`. Then the January
threshold rule and the four conditions used for v4, unchanged, with `v1_fixed` as the old model. v5
is submitted only if all four hold; otherwise v1 without the bug.

    python scripts/ssl_cm_decide.py threshold --rule jan --run v5
    python scripts/ssl_cm_decide.py compare --rule jan --short --old v1_fixed --new v5

**Result (25 December 2026): v5 is not adopted; v1 without the bug stays.** Two of the four conditions fail,
both narrowly:

| Condition | v1_fixed | v5 | Holds |
|---|---|---|---|
| In-the-Wild balanced error, lower | 3.77 % | 5.01 % | no |
| Indian test balanced error, within 0.5 | 3.55 % | 0.00 % | yes |
| Real-voice proxy called real, at least as high | 97.94 % | 98.92 % | yes |
| Short clips balanced error, lower | 24.82 % | 25.09 % | no |

v5 is not worse everywhere. On hard1 its EER is 21.7 % (v1_fixed 24.6 %) and its accuracy 77.4 % (75.0 %),
and at equal error In-the-Wild is 2.5 % (3.1 %). But it calls 52 % of real IndicTTS clips fake (v1_fixed
29 %), and both miss over 84 % of replayed fakes. hard1 was never part of this rule, so it does not change
the decision. Files: `experiments/ssl_cm/decision_v1_fixed_vs_v5_jan.json`.

The three official rows above are used only as a diagnosis: no Podonos clip or per-clip score is
used for training, for the threshold or for the choice.

## The harder test, hard1 (fixed on 24 December 2026, before any model is scored on it)

Our own tests forecast about 94 % on the Podonos studio track and Podonos measured 86.23 %. A test
that cannot forecast cannot tell us which change helps. `scripts/build_hard_test.py` builds `hard1`
from four labelled public sources: EchoFake (new zero-shot clones and replayed audio), ML-ITW (social
media, Hindi first), IndicTTS (16 languages) and a set of commercial voices. Half of the clips are
cut to 0.8-4 s; a third each go through file, narrowband and wideband phone codecs. The same recipe
applies to real and fake clips. Known gaps: no EVS codec, no real phone calls, and a few speakers may
overlap with training (both use Common Voice). Contents without audio: `experiments/hard_test/hard1.tsv`.

**Use.** Measurement only: never for training or a threshold. Accuracy is reported at each model's own
January threshold, as the mean over real and fake clips.

**Is it a good test?** It is only useful as a forecast if v1, at the threshold of its submission,
scores near its official results (studio 86.2, wideband 84.6, narrowband 79.4 %). The result is
recorded whatever it is; hard1 is not re-tuned to match.

**Result (24 December 2026, v1 without the scoring bug, at its December-rule threshold 8.0).** File
codecs 79.1 %, wideband 73.2 %, narrowband 73.4 %; Podonos measured 86.2, 84.6 and 79.4 %. So hard1 is
6 to 11 points harder than Podonos: closer than the old estimates for narrowband,
about the same for studio and further off for wideband, and pessimistic instead of optimistic. It is a stress test, not a forecast.
What it shows about v1 (real called fake / fakes missed):

| Part | Real called fake | Fakes missed |
|---|---|---|
| IndicTTS, 16 languages | 49.7 % | 12.8 % |
| EchoFake, not replayed | 7.0 % | 24.7 % |
| EchoFake, replayed | 5.3 % | 71.3 % |
| ML-ITW Hindi | 20.6 % | 18.7 % |
| All clips of 2 s or less | 46.1 % | 14.5 % |

The Indian test used so far (0 % EER) hid the first row completely.

## v6 (planned on 24 December 2026)

**A correction.** Training already holds 60 clips from each MLAAD model, which include recent ones
(ElevenLabs v3, Chatterbox, F5-TTS, Qwen3-TTS), so missing new voices is not the main gap. In our mix
the real and the fake clips come from different recordings, so a model can learn the recording
instead of the machine. This is a hypothesis; short runs will test it.

**Data.** `prep6`: about 13,000 AI copies of our own real training clips by six engines (Vocos,
BigVGAN, HiFi-GAN, UnivNet, SNAC, Mimi). A copy keeps the words, speaker and room of the real clip,
which is in training too. One engine is kept for validation.

**Order.** One change at a time in short runs on the same steps and seed; the best goes to one long
run. The rules for sending a model to Podonos stay those written for v5.

### Short runs for v6 (fixed on 24 December 2026, before any of them is run)

Each run: XLS-R 300M, short clips at their own length, 5,000 steps, the last step kept. Each differs
from `base` in one thing (`ABLATE` in `research/training/ssl_cm.py`):

| Run | Change |
|---|---|
| base | v5's training data |
| indian | plus real Indian speech (IndicVoices, 22 languages, about 5,800 clips), an AI copy for nearly every one, and about 2,400 Indian text-to-speech clips made for phone channels |
| copies | plus AI copies of our other real clips (`prep6`) |
| replay | a quarter of the clips, real and fake, played through a simulated loudspeaker |

Runs are compared on hard1 by equal error rate, which needs no threshold, as the mean over its four
sources. A change is kept if it lowers that mean by at least 1 point and raises the In-the-Wild error
rate by no more than 1 point. The kept changes go together into one long run. Choosing among four runs
on hard1 makes the winner's hard1 score slightly optimistic, so Svarah (real Indian English, never
used to choose) and the next official Podonos result are the independent checks.

**Result for `replay` (25 December 2026): dropped.** The mean equal error rate over hard1's four sources is
21.94 % against 21.31 % for `base`, so it rose by 0.6 points where the rule asks for a fall of 1. On the
replayed EchoFake clips it is 31.3 % against 31.0 %: a simulated loudspeaker did not teach the model real
replays. Its In-the-Wild test was not run, because it could no longer change the outcome.
Comparison: `python scripts/v6_compare.py --runs v6_replay`.

**Result for `indian` (25 December 2026): kept.** The mean over hard1's four sources fell from 21.31 % to
19.99 %, 1.3 points where the rule asks for 1, and In-the-Wild stayed at 7.11 % (the scores differ clip by
clip; the error rates happen to be equal). The gain is almost all on Indian voices:

| hard1 source, equal error rate | base | indian |
|---|---|---|
| IndicTTS | 34.89 % | 26.12 % |
| ML-ITW | 17.04 % | 16.62 % |
| EchoFake | 26.50 % | 28.67 % |
| vendors | 6.79 % | 8.56 % |

EchoFake and vendors got worse by about 2 points each, and replayed EchoFake clips went from 31.0 % to
35.7 %. The long run has to be checked for both. The margin is small and comes from one seed.
Comparison: `python scripts/v6_compare.py --runs v6_indian`.

**Result for `copies` (25 December 2026): dropped.** The mean over hard1's four sources is 20.95 % against
21.31 % for `base`, a fall of 0.4 points where the rule asks for 1. IndicTTS improved most of all runs
(34.9 % to 23.8 %), but ML-ITW (17.0 % to 20.7 %) and vendors (6.8 % to 11.6 %) got worse. Its In-the-Wild
test was not run, because it could no longer change the outcome.
Comparison: `python scripts/v6_compare.py --runs v6_copies`.

So the long run is v5's training data plus `indian`, and nothing else.

**Long run (fixed on 25 December 2026, before it starts).** Stage `kaggle-train6`: the v5 recipe unchanged
(XLS-R 1B, 30 layers, short clips at their own length, 20,000 steps, best validation checkpoint) with the
`indian` data added. It goes to Podonos in January only if all four conditions written for v5 hold against
`v1_fixed`; otherwise `v1_fixed` stays. Its hard1 scores are compared with v5's, source by source, because
`indian` made EchoFake and vendors worse in the short runs. That comparison is reported, not a condition.

Note on the real-voice estimate (v1 re-scored with the bug fixed, cutoff 8.0, 680 clips per channel):
it calls 5.1 % of real clips fake on file, 4.7 % wideband and 5.0 % narrowband. Podonos measured
15.1, 21.6 and 21.4 %. So this estimate is far too optimistic to forecast the official false-alarm
rate; it only compares our models with each other.

Svarah, v1 with the bug fixed (312 real clips of Indian-accented English, file quality, cutoff 8.0):
9.3 % called fake, all of them shorter than 2 s (29 of 76; 0 of 236 longer clips). At cutoff 9.75:
4.2 %. So with Indian English v1's problem is clip length, not the accent; the high false alarms on
Indian languages in hard1 are not explained by this set, which has no phone codecs and only English.

**Result of the long run (26 December 2026): v6 is adopted for January.** All four conditions hold:

| Condition | v1_fixed | v6 | Holds |
|---|---|---|---|
| In-the-Wild balanced error, lower | 3.77 % | 3.55 % | yes |
| Indian test balanced error, within 0.5 | 3.55 % | 0.00 % | yes |
| Real-voice proxy called real, at least as high | 97.94 % | 98.43 % | yes |
| Short clips balanced error, lower | 24.82 % | 18.35 % | yes |

The In-the-Wild and real-voice margins are small (0.2 and 0.5 points). File:
`experiments/ssl_cm/decision_v1_fixed_vs_v6_jan.json`. The hard1 comparison (reported, not a condition):

| hard1 source, equal error rate | v1_fixed | v5 | v6 |
|---|---|---|---|
| EchoFake | 22.00 % | 18.33 % | 17.33 % |
| IndicTTS | 28.22 % | 25.55 % | 23.45 % |
| ML-ITW | 22.97 % | 15.17 % | 14.90 % |
| vendors | 8.88 % | 4.04 % | 4.37 % |
| mean | 20.52 % | 15.77 % | 15.01 % |
| EchoFake, replayed only | 26.33 % | 23.67 % | 24.67 % |

At its own cutoff v6 still misses 81 % of the replayed fakes and calls 62 % of the real IndicTTS clips fake
(v5: 88 % and 52 %). Averaging the scores of v1, v5 and v6 was looked at on hard1: the mean stays at 15.1 to
16.1 %, so combining old models does not fix this.

## v7 (planned on 26 December 2026, before any v7 run)

**Aim.** The two failures above. The simulated loudspeaker of `replay` did not help, so v7 uses real recordings.

**Data.** `prep8` in `research/training/ssl_cm.py`, added to v6's data:

- `echo`: EchoFake, train split (MIT), up to 3,000 clips of each kind (real, fake, and both replayed and
  re-recorded). Its voice models and its players and recorders all differ from those of the open-set split that
  hard1 uses. Every speaker heard in hard1 is left out.
- `indictts`: IndicTTS challenge (CC BY 4.0), 8 of its 16 languages. The other 8 are never trained on: Assamese,
  Bengali, Dogri, English, Malayalam, Marathi, Sanskrit, Tamil (a seeded draw).

**Short runs.** As for v6 (XLS-R 300M, 5,000 steps, same seed), and the base is `v6_indian`. hard1 is compared by
the mean equal error rate of its four sources, with IndicTTS counted only on the 8 languages left out. A change is
kept if that mean falls by at least 1 point and In-the-Wild rises by at most 1. What is kept goes into one long run
with v6's recipe.

**Short-run results (27 December 2026).** Equal error rate in percent; IndicTTS on the 8 languages left out.

| Run | EchoFake | IndicTTS | ML-ITW | Vendors | Mean | EchoFake replayed | In-the-Wild | Rule |
|---|---|---|---|---|---|---|---|---|
| `v6_indian` (base) | 28.67 | 25.62 | 16.62 | 8.56 | 19.87 | 35.67 | 7.11 | |
| `v7_echo` | 19.17 | 25.24 | 15.73 | 11.31 | 17.86 | 27.33 | 4.98 | kept (-2.01, -2.13) |
| `v7_indictts` | 29.17 | 17.46 | 19.52 | 11.31 | 19.37 | 37.33 | 5.48 | dropped (-0.50, -1.63) |

Most of the gain of `echo` is on EchoFake itself. Vendors got worse in both runs (8.56 to 11.31), so it is the
part to watch in the long run. The long run is stage `kaggle-train7`: v6's recipe plus `mix8.tsv`.

**v7 or v6.** The January cutoff rule and the same four conditions, with v6 as the old model. If one fails, v6 stays.

**Result (27 December 2026): v6 stays.** v7 fails two of the four conditions
(`experiments/ssl_cm/decision_v6_vs_v7_jan.json`). Percent, each model at its own January cutoff:

| | v6 (0.5) | v7 (1.75) | |
|---|---|---|---|
| In-the-Wild balanced error | 3.55 | 3.19 | holds |
| Indian balanced error | 0.00 | 0.07 | holds |
| Real-half proxy called real | 98.43 | 96.03 | fails |
| Short-clip balanced error | 18.35 | 26.10 | fails |

Not part of the rule. Equal error rates: In-the-Wild 2.29 to 2.80; hard1 mean 15.01 to 13.16 (EchoFake 17.33 to
10.33, replayed part 24.67 to 16.00, IndicTTS 23.45 to 24.98, ML-ITW 14.90 to 12.83, vendors 4.37 to 4.52). At the
cutoffs v7 misses 32.7 % of the replayed fakes instead of 80.7 %, but flags more real clips: clean English 21.1 %
instead of 12.5 %, replayed real clips 5.7 % instead of 1.0 %, Svarah 3.2 % instead of 1.9 %.

The plain average of the two logits, tried after these results, does not pass either (cutoff 2.75: In-the-Wild
4.55, Indian 0.07, proxy 99.46, short clips 19.99), although its hard1 mean equal error rate, 12.86, is the lowest.

The short runs measured neither clean English nor short clips, so they gave no warning. The next ones should.

**Limits.** EchoFake and IndicTTS now also give training data, so these two parts of hard1 become easier for v7 than
wholly new data would be. ML-ITW, vendors, In-the-Wild, Svarah and the official Podonos result stay independent.

## v8 (planned on 28 December 2026, before any v8 run)

**Aim.** Keep v7's gain on replayed fakes without its extra false alarms on real speech. In v7, EchoFake makes up
16 % of the fake clips heard in training and 14 % of the real ones, which leaves less room for clean studio speech.

**Short runs.** As for v7 (XLS-R 300M, 5,000 steps, same seed), each with v7's data (`echo`) and other shares:

- `echolow`: a third of EchoFake's weight, for its real and its fake clips.
- `echoclean`: EchoFake as in v7, and twice the weight for the clean studio readers (EARS, Expresso, Jenny).

**Rule.** The base is `v6_indian`: hard1 mean 19.87 (IndicTTS on the 8 languages, as for v7), In-the-Wild 7.11, clean
English 16.40, short clips 28.27, all equal error rates. Clean English is `clean_en` against the In-the-Wild fakes;
short clips are those of `short_clips.tsv`. A run is kept if the hard1 mean falls by at least 1 point and none of
the other three rises by more than 1. If both are kept, the lower mean of hard1, clean English and short clips wins.

**Check of the method.** `v7_echo`, the small model of v7, is measured the same way. If it passes this rule although
the long v7 run got worse on clean and short speech, small models do not show the problem, and no long run is
started on their word alone.

Result of this check (28 December 2026, before any v8 result): `v7_echo` passes. Clean English went from 16.40 to
8.84 and short clips from 28.27 to 20.02, so the small model improved where the long v7 run got worse (9.15 to 11.41
and 18.72 to 25.39, v6 to v7, same measure). The v8 short runs alone therefore cannot decide on a long run. The cause
is not known: it can be the size of the model, the longer training, or chance between runs (v5 had 26.04 on short
clips).

**Short-run results (28 December 2026, equal error rates in %).**

| Run | hard1 mean | EchoFake | replayed | IndicTTS | MLITW | vendors | In-the-Wild | clean English | short clips |
|---|---|---|---|---|---|---|---|---|---|
| `v6_indian` (base) | 19.87 | 28.67 | 35.67 | 25.62 | 16.62 | 8.56 | 7.11 | 16.40 | 28.27 |
| `v7_echo` | 17.86 | 19.17 | 27.33 | 25.24 | 15.73 | 11.31 | 4.98 | 8.84 | 20.02 |
| `v8_echolow` | 18.74 | 22.17 | 30.00 | 25.62 | 15.86 | 11.31 | 4.47 | 9.99 | 20.02 |
| `v8_echoclean` | 18.49 | 18.83 | 27.00 | 26.94 | 17.52 | 10.66 | 6.10 | 10.26 | 20.02 |

Both runs are kept. The mean of hard1, clean English and short clips is 16.25 for `echolow` and 16.26 for `echoclean`,
so `echolow` wins by the rule, but in practice this is a tie. Neither beats `v7_echo` (15.57), which has v7's own
shares: in these small models, the new shares did not help clean speech. `echolow` is better than `v7_echo` only on
In-the-Wild. The three equal values on short clips were checked: the scores differ, but each run misses 36 of 181 fake
clips and flags 27 of 134 real ones. As decided above, no long run is started on these results alone.

**v8: v6 trained a little further (planned on 28 December 2026, before the run).** Instead of a new long run, v8
starts from the v6 checkpoint (`kaggle-tune`) and hears the data and shares of `echolow` for at most 4,000 more steps,
with a new optimizer and a lower rate (2e-6 instead of 5e-6, body; 20 times that for the head, as before). Everything
else is as in v7. The aim is part of v7's gain on replayed fakes while staying close to v6 on real speech. The short
runs do not show that this will work: they trained small models from the start. One run only; the checkpoint with the
lowest validation error is kept, as for v6 and v7, and v6 itself (step 0) is measured but not saved. The run stops at
once if v6 has more than 10 % validation error there, which would mean wrongly loaded weights or data.

**v8 or v6.** The January cutoff rule and the same four conditions, with v6 as the old model. If one fails, v6 stays.

**Result (31 December 2026): v6 stays.** v8 fails the third condition.

| Condition | v6 | v8 | Met |
|---|---|---|---|
| In-the-Wild balanced error, lower | 3.55 | 3.00 | yes |
| Indian balanced error, at most 0.5 higher | 0.00 | 0.00 | yes |
| real-half proxy called real, at least as high | 98.43 | 96.52 | **no** |
| short-clip balanced error, lower | 18.35 | 15.03 | yes |

The cutoffs are 0.5 for v6 and 1.5 for v8. The loss on the proxy comes from one reader: LJSpeech falls from 95.0 to
78.75 (80 clips in three versions), while VCTK (99.89) and LibriTTS (97.89) are the same for both. Without a cutoff,
v8 is not better on In-the-Wild (equal error rate 2.71 against 2.29). Its validation error during training never fell
below that of v6 (3.19 against 3.06).

**v6 and v8 averaged (planned on 31 December 2026, before computing it).** The run `v6_v8` is the plain mean of the
two logits of each clip. The weight is fixed at one half and is not tuned. It gets its own cutoff by the January rule
and replaces v6 only if the same four conditions hold. The scores of both models were known when this was planned, so
a pass is weaker evidence than for a new model. It also takes twice the computing time per clip.

Result (31 December 2026): v6 stays. The average (cutoff 1.0) has In-the-Wild 3.25, Indian 0.00 and short clips 16.87,
all within the conditions, but calls 97.75 % of the real-half proxy real, below the 98.43 of v6. No other weight is
tried.

**v8 on the remaining sets (31 December 2026, for the record; not part of the rule).** On hard1, v8 is better than
v6: equal error rate 18.30 against 21.51, and at the January cutoffs it catches 81.01 % of the fakes against 72.14 %,
while calling 82.13 % of the real clips real against 83.25 %. On Svarah (312 real Indian clips) it calls 96.79 % real
against 98.08 % for v6. As on the proxy, the gain on fakes comes with a small loss on real speech.

## v9 (planned on 1 January 2027, before any v9 run)

**Aim.** Stop calling clean studio recordings of real readers fake, and keep v8's gain on fakes. On hard1, v6 and v8
both flag about six in ten real IndicTTS studio clips (61.5 and 62.1 %), and v8 failed the January rule on one studio
reader, LJ Speech. The likely cause, not proven: "very clean, one steady reader" has come to mean "fake".

**New data** (stage `kaggle-prep9`):

- about 3,500 real studio clips from many readers: Tamil and Chilean Spanish (OpenSLR 65, 71), British and Irish
  dialects, CMU Arctic, 17 African languages (WAXAL), audiobooks in 7 languages (CML-TTS) and 4 single readers
  (German, Hungarian, Romanian, Maithili). Each reader gives at most a quarter of its part, except the single readers;
- one AI copy of each of these clips, with the six engines of v6, so that clean speech is as often fake as real;
- about 2,300 clips of Gemini voices (2.5 Pro, 21 voices; 2.0 Flash, 2 voices), because v8 still misses 28 % of the
  ML-ITW fakes.

Rule 1 holds: no VCTK, LJ Speech or LibriTTS, and no clip of Hi-Fi TTS or of any test set. IndicTTS is not added again.
ElevenLabs stays unseen on purpose, so that `vendors` keeps testing it.

**Watched readers.** One reader in eight, the Hungarian reader and one Gemini voice in eight, with their AI copies, are
kept out of training (`mix9v`, `mix9vc`) and scored at each validation.

**Run.** As v8: v6 trained a little further (`kaggle-tune`, at most 4,000 steps, same rates and EchoFake shares), with
the new data added. One run. The checkpoint with the lowest mean of the usual validation error and the error on the
watched readers is kept. If no checkpoint is below v6 (step 0) on that mean, v9 is dropped without the long tests.

**v9 or v6.** The January cutoff rule and the same four conditions, with v6 as the old model. If one fails, v6 stays.

**Check of the cause (1 January 2027, before any v9 run).** v6 and v8 scored 419 real clips of 178 of the new readers,
a small sample of `prep9`, each at its January cutoff (real clips called fake):

| Part | Clips | v6 | v8 |
|---|---|---|---|
| CMU Arctic | 54 | 1 | 5 |
| British and Irish dialects | 96 | 1 | 1 |
| CML-TTS audiobooks | 84 | 1 | 3 |
| Tamil and Chilean Spanish (OpenSLR) | 72 | 12 | 11 |
| WAXAL | 68 | 3 | 3 |
| German, Hungarian, Maithili readers | 45 | 3 | 2 |
| all | 419 | 21 | 25 |

The cause named above holds only in part. Neither model distrusts clean studio speech in general: the median clip is
well on the real side. The errors sit on some recordings, mostly the OpenSLR ones, for both models. v8 is worse than v6
on English (6 against 2 of 150, on Arctic above all), the same direction as LJ Speech, but too few clips to be sure.

**Changes to the plan.**

- The Romanian reader is dropped. Both models are certain that all its clips are AI (logits near 13), and its card does
  not say that a person read them. The first build still holds it; its real clips are filtered out before training. AI
  copies of it may stay, because they are fake either way.
- Podonos is English, so Arctic and the dialects get twice the weight of the other new real sources. The Indian test
  stays a condition, not an aim.

**The build (1 January 2027, no training yet).** `prep9` ended with 3,398 real clips for training (Romanian taken out),
2,185 Gemini clips and 3,548 AI copies; the watched set has 613 real clips, 180 Gemini clips and 613 AI copies. No clip
occurs twice and no voice is in both parts.

**How v9 is trained and chosen** (stage `kaggle-tune9`):

- The usual validation set stays exactly that of v8, so its error can be compared. No new clip joins it, and the new AI
  copies made by the engine it holds out (SNAC) are not trained on either. Otherwise v9 would look better there
  without being better.
- At step 0 and every 1,000 steps both sets are scored; every score on the watched set is written to a file.
- The new real clips make up about a fifth of the real speech the model hears.
- A limit: the audiobook readers of CML-TTS come from LibriVox, as do those of MLS, which v6 was trained on. Some
  watched audiobook readers may therefore not be new to it.

**Every new voice checked with v6 (before training).** v6 scored 1,038 clips: 2 of each reader (10 of each single
reader), 5 of each Gemini voice and 25 of each copy engine, in both parts. Cutoff 0.5.

- The Romanian set stands alone: all 10 clips are called AI, with a median score of 12.5. No other reader has a median
  above 6. Nine other readers have both clips flagged, with scores from 0.8 to 6.2. They belong to sources that say people
  were recorded and whose other readers are mostly called real, so they stay in: they are the mistakes v9 should learn from.
- Most flagged: OpenSLR Tamil (17 of 96) and Chilean Spanish (4 of 36), Igbo (5 of 12) and Hausa (4 of 10) of WAXAL.
  English (Arctic and dialects): 1 of 97.
- AI voices caught: Gemini 101 of 115, copies of the watched readers 115 of 150.
- On 241 of the watched clips v6 has an equal error rate of about 10 %, so the watched set leaves room to see a change.
  On clean English readers there is little left to gain, so a large step on Podonos is not expected from this data.

**v9 training (1 January 2027).** 4,000 steps in 1.5 h on two GPUs. Lower mean is better; step 0 is v6.

| Step | Usual validation EER | Watched EER | Watched real called AI | Watched fakes caught | Mean |
|---|---|---|---|---|---|
| 0 (v6) | 3.06 | 12.23 | 6.20 % | 79.70 % | 7.65 |
| 1,000 | 3.81 | 5.20 | 0.82 % | 87.26 % | 4.50 |
| 2,000 | 3.38 | 6.04 | 1.47 % | 88.02 % | 4.71 |
| 3,000 | 3.06 | 5.55 | 1.47 % | 88.90 % | 4.31 |
| 4,000 (kept) | 3.31 | 5.26 | 1.47 % | 89.53 % | 4.28 |

v9 is below v6 on the mean, so it goes on to the January checks. The watched voices come from the collections and AI tools
v9 trained on, and the usual validation error did not improve, so this is not yet a gain on unfamiliar audio.

**January checks, v9 against v6 (1 January 2027).** Each model at its own January cutoff: 0.5 for v6, 2.0 for v9.

| Check | v6 | v9 | Needed | Result |
|---|---|---|---|---|
| In-the-Wild balanced error | 3.55 | 2.00 | lower | pass |
| Indian balanced error | 0.00 | 0.92 | at most 0.50 | **fail** |
| Studio real voices called real (3 channels pooled) | 98.43 % | 99.51 % | at least as high | pass |
| Short clips balanced error | 18.35 | 9.42 | lower | pass |

- One condition fails, so by the rule v6 stays the January entry.
- The Indian loss is 14 of 760 fakes missed, 13 of them Bengali and 1 Tamil; no real Indian voice is flagged.
- In-the-Wild: fakes caught 93.15 % to 96.11 %, real called real 99.75 % to 99.90 %.
- Studio voices by channel (studio, 16 kHz, 8 kHz): v6 98.82, 98.24, 98.24; v9 99.85, 99.41, 99.26. The one drop is
  LJSpeech at 8 kHz, 97.50 to 96.25 (one clip of 80).
- Part of the studio gain comes from the higher cutoff: at 0.5, v9 is close to v6 on the studio voices.
- The studio check holds real voices only. It says nothing about how many Podonos fakes v9 catches.

**Hard set and Svarah, v9 against v6 (measurement only, not part of the rule).** Same cutoffs as above.

| Measure | v6 (0.5) | v9 (2.0) |
|---|---|---|
| Hard set: EER | 21.51 | 14.16 |
| Hard set: fakes caught (2,175) | 72.14 % | 71.63 % |
| Hard set: real called real (2,143) | 83.25 % | 94.73 % |
| Svarah: real Indian voices called real (312) | 98.08 % | 99.36 % |

v9 separates the hard set better, but at its January cutoff the gain shows as fewer false alarms, not as more fakes
caught. At 0.5 it would catch 78.85 % with 91.65 % of real clips called real; the cutoff is fixed by the rule and stays 2.0.

## v10 (planned on 1 January 2027, before any v10 data or run)

**What v9 misses.** v9 (cutoff 2.0) scored 1,125 recent English AI clips, `experiments/ssl_cm/v9/tools10/scores.tsv`.
Measurement only: some of these sets state no licence, so they are not trained on.

- Part a, 38 tools, mostly one fixed voice each: 653 of 728 caught (89.7 %). ElevenLabs v3 and GPT-4o mini TTS 40 of 40
  each, Cartesia 37 of 40. CosyVoice 3 and Dia 1 of 16 each, Llasa 4 of 16, Zonos and MOSS-TTS 10 of 16 each.
- Part b, mostly the weak tools again with many voices (397 clips): VoxCPM cloning varied voices 3 of 20, but 15 of 16 with
  one fixed voice in part a. Dia cloning 12 of 19, Qwen3 and Zonos cloning 16 of 20, XTTS and Chatterbox 20 of 20.
- MLAAD clips of Llasa, MOSS-TTS and Zonos are nearly all caught (58 of 63). v9 was trained on MLAAD, so this shows only
  that the same tools are missed in other voices and recordings.
- English ML-ITW fakes: 48 % caught, about the same for clean, coded, short and long clips. 16 of 39 voices are missed
  completely and 10 are always caught.

Likely cause, not proven: recent cloning tools copy the sound of the reference recording as well as the voice, and v9 has
heard each tool with too few voices and recordings. More tools would then help less than more voices per tool.

**New data: our own clones.** Modern cloning tools copy many different real readers from our existing training clips.
The real clip stays in training next to its clone, so the model has to hear the synthesis and not the room or the reader.

- Tools, all Apache-2.0 by their model cards: VoxCPM2, CosyVoice 3, Qwen3-TTS Base and Zonos v0.1.
- About 1,500 English clones per tool, each of a different real clip where possible, about 6,000 in all.
- No reference voice from Common Voice (so none from GLOBE), VCTK, LJ Speech, LibriTTS or any test set.
- Dia, Llasa and MOSS-TTS are not generated. If v10 improves on them too, it has learned more than four tools.
- One reader in eight is kept out of training and watched, as in v9.
- Generation needs a GPU and its speed is not measured. A trial of 20 clips per tool comes first; its clones are checked
  for silence, length and wrong words, and a tool that fails is dropped.

**Run.** v9 trained a little further with the new clones, in the way v9 was trained from v6. One run.

**v10 or the entry.** The January cutoff rule and the same four conditions, against the model that is the entry by then. The
1,125 clips above are a report, not a condition. Their tool names were seen when this plan was made, so the three tools left
out are the fairer part.

**v6 on the same 1,125 clips (each model at its January cutoff; a report, not a condition).** v6 catches slightly more:
668 against 653 of 728 in part a (91.8 and 89.7 %), and every clip they disagree on there goes to v6 (15 to 0, mostly Zonos,
MOSS-TTS and Qwen3). In part b it is 306 against 310 of 397. So v9's gain is on real voices, not on recent AI tools.

**Clone trial (1 January 2027): the cause holds, for two tools of three.** Each tool copied the same 20 real English readers of
the training mix (4 each of Arctic, dialects, VoxPopuli, Earnings-22 and People's Speech), saying another reader's sentence.
Called AI, each model at its January cutoff (`experiments/ssl_cm/clone_trial/scores.tsv`):

| Clips | v6 | v9 | Seconds of GPU per clone |
|---|---|---|---|
| the 20 real recordings | 0 | 0 | |
| CosyVoice 3 | 20 | 20 | 6 |
| Qwen3-TTS Base | 16 | 14 | 18 |
| VoxCPM2 | 7 | 5 | 12 |

- Of the 15 VoxCPM2 clones that v9 misses, 11 copy the 12 everyday recordings (VoxPopuli, Earnings-22, People's Speech) and 4 the
  8 studio ones. So the sound of the copied recording matters, as supposed. Small counts.
- v6 and v9 were both trained on these collections' real clips, which may be part of why their clones pass as real.
- CosyVoice 3 is not weak on varied readers; the 1 of 16 above came from one voice. It gets a small share only.
- One Qwen3 clone got stuck repeating a word (32 s). Clones with over 30 % wrong words are dropped. Zonos failed on the GPU (a
  device error) and made nothing; it is tried again first thing in the full run and left out if it fails.

**Change to the data plan.** About 3,500 clones instead of 6,000: VoxCPM2 about 1,700, Qwen3 1,200, CosyVoice 3 300, Zonos 300 if it
works. At the speeds above that is about 6 to 7 hours of a two-GPU session.
