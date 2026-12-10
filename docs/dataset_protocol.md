# Dataset Protocol

Rules:
- Raw audio stays outside Git under `$TRUSTVOICE_DATA_ROOT`.
- Every dataset has an adapter that maps to the standard schema in `research/datasets/schema.py`.
- Licence and access facts are recorded **only when verified from an official source**, with the date and URL. Anything else is marked **UNVERIFIED** and must not be relied on.

## 1. Standard metadata schema

`sample_id, audio_path, language, speaker_id, source_speaker_id, label, attack_type, generator_id, sample_rate, codec, channel_count, noise_condition, split, license` + `extra` (dataset-specific fields, kept verbatim).

Field semantics are documented in the `schema.py` docstring. Key conventions:
- `None` means "not provided by the source". Values are never guessed.
- `speaker_id` for a spoof is the **target identity** being imitated.
- `attack_type` is filled only from documented sources.
- `audio_path` is relative to the dataset root.
- The schema rejects bona fide rows with a generator, spoof rows without one, absolute paths, and labels or splits outside the allowed set.

## 2. Dataset status

| Dataset | Role | Licence (verified?) | Access | Size | Adapter |
|---|---|---|---|---|---|
| **ASVspoof 5** v0.1 | Primary anti-spoofing | ODC-By 1.0 (database), CC BY 4.0 (bona fide speech). **Verified**, README/LICENSE in the Zenodo record | Direct download, Zenodo [10.5281/zenodo.14498691](https://doi.org/10.5281/zenodo.14498691) | 142.3 GB | ✅ `asvspoof5.py` |
| ASVspoof 2019 | Additional anti-spoofing | ODC-By 1.0. **Verified**: Zenodo record metadata (record 6906306), the shipped `LICENSE_text.txt` (ODC-By text) and README line 104 ("free to use this database under Open Data Commons Attribution License (ODC-By)") | Direct download, Zenodo. **LA on disk** (train 25,380, dev 24,986, eval 71,933 files) | LA.zip 7.6 GB, PA.zip 17.7 GB | ⏳ (LA eval scored via `score_aasist.py`) |
| ASVspoof 2021 LA | Evaluation (eval set only, codec/channel conditions) | ODC-By 1.0. **Verified** from Zenodo record metadata (record 4837263) | Direct download, Zenodo; keys from asvspoof.org | 7.8 GB | ⏳ |
| ASVspoof 2021 DF | Evaluation (eval set only, compression codecs) | **ODbL 1.0 (ODC Open Database License, share-alike)** per Zenodo record metadata (record 4835108). A 2022 organisers' announcement says ODC-By; the record says ODbL, so the record is followed until clarified | Direct download, Zenodo; keys from asvspoof.org | 34.5 GB | ⏳ |
| WaveFake | Additional anti-spoofing | CC BY-SA 4.0. **Verified** from Zenodo record metadata (record 5642694); ShareAlike affects redistribution of derived datasets | Direct download, Zenodo | 28.9 GB | ⏳ |
| In-the-Wild | Real-world generalisation (evaluation) | CC BY-SA 4.0 per the authors' Hugging Face card (`mueller91/In-The-Wild`). **Partly verified**: the Fraunhofer AISEC page is reported (search snippet, not read) to say Apache 2.0 and is unreachable from here; resolve the conflict before any redistribution | Open download, Hugging Face (one ZIP); 58 public figures, 20.8 h bona fide / 17.2 h spoof (as stated by Fraunhofer) | — | ⏳ |
| MLAAD v12 | Multilingual synthetic speech (spoof only; bona fide side is M-AILABS, no Indian languages); **evaluation only** here | CC BY-NC 4.0. **Verified** 2026-12-10 from the repo `LICENSE` file and README: "strictly for non-commercial academic research use". The LICENSE says v1–v7 were released "under different licensing terms" (not checked) and offers a commercial licence from the authors | **Gated** (auto-approve) on Hugging Face; README and LICENSE readable, audio and `meta.csv` refused (403) until the account accepts the terms. Tree listing (2026-12-10): 82 language folders; Indian languages Hindi 11 TTS models, Tamil 6, Bengali 4, Marathi/Gujarati/Kannada/Malayalam 3 each, Urdu 2, Punjabi/Odia/Nepali 1 each, about 1,000 clips per model; no Telugu | Hindi folders about 4.2 GB | ✅ `scripts/mlaad_indian_pilot.py` (sampled evaluation) |
| IndicSynth | Hindi (and 11 Indian languages) synthetic speech | CC BY-NC 4.0 per HF card (`vdivyasharma/IndicSynth`), **non-commercial**. **Verified** (card): Hindi config present; generators XTTS v2 (fine-tuned), VITS, FreeVC24 (card; the Hindi metadata, profiled 2026-12-06, has only XTTS v2 101,188 and FreeVC24 104,650 clips, no VITS); mimicry and diversity subsets; bona fide sources from IndicSUPERB | Open download, Hugging Face. Hindi: 107 parquet shards, 56.0 GB | — | ⏳ |
| AI4Bharat Kathbath (IndicSUPERB) | Hindi genuine speech (IndicSynth's bona fide source) | CC BY 4.0 per HF card (`ai4bharat/Kathbath`). **Verified** (card metadata; terms behind the gate) | **Gated** on Hugging Face; `hindi` config. Access requested 2026-12-06; downloads still refused (403, not on the authorised list) at 13:25 and 20:05 UTC that day; the file list is visible (Hindi: 32 train + 2 valid parquet shards, about 16 GB), so approval is not instant. Licence wording differs: the card's `license` field says CC BY 4.0, while its licensing text describes CC0 packaging. Read the terms behind the gate before use | — | ⏳ |
| AI4Bharat IndicVoices | Multilingual genuine speech | CC BY 4.0 per the HF dataset card. **Verified** (card metadata only; full terms are behind the gate) | **Gated** on Hugging Face (`ai4bharat/IndicVoices`): accept terms with an HF account and use an access token. 22 language configs incl. hindi, bengali, tamil, marathi, telugu. **No English** | — | ⏳ |
| Mozilla Common Voice | Multilingual genuine speech | **UNVERIFIED**: site not reachable | **UNVERIFIED** | — | ⏳ |
| VoxCeleb | Speaker verification | **UNVERIFIED**: site not reachable | **UNVERIFIED** | — | ⏳ |

Verification date for all "Verified" entries: 2026-12-05, except MLAAD (2026-12-10), ASVspoof 2021, In-the-Wild, IndicSynth and Kathbath (2026-12-06). Hugging Face entries are verified from the card's `license` field only; card licences are self-declared by the uploader.

## 3. ASVspoof 5: verified protocol facts

Facts were checked by profiling the real protocol files. All protocol md5s match the README (they are listed in `datasets/metadata/asvspoof5_summary.json`).

**Documentation caveats.** The README says "FIVE columns" for the 10-column track-1 files. It also lists file names (`ASVspoof5.dev.trial.txt`, `ASVspoof5.eval.enroll.tsv`) that differ from the shipped names (`*.track_2.trial.tsv`, `*.track_2.enroll.tsv`). The parser follows the shipped files.

| | train | dev | eval |
|---|---|---|---|
| Utterances | 182,357 | 140,950 | 680,774 |
| Bona fide / spoof | 18,797 / 163,560 | 31,334 / 109,616 | 138,688 / 542,086 |
| Speakers | 400 | 785 | 737 |
| Attacks (`generator_id`) | A01–A08 | A09–A16 | A17–A32 |
| Attacker adaptation tags | AC2, AC3 | AC1–AC3 | AC1–AC3 |
| Codec / channel conditions | none supplied | none supplied | 11 conditions (C01–C11) on 509,172 files, plus 171,602 uncoded |

- **Speaker-disjoint:** 0 shared speakers between any pair of splits. **Generator-disjoint:** 0 shared attacks. Every dev and eval attack is unseen in training.
- `KEY == bonafide` ⇔ `ATTACK_LABEL == bonafide` ⇔ `ATTACK_TAG == "-"` holds on every row. The parser enforces it.
- Eval coded files carry `CODEC_SEED`, the eval utterance they were coded from. 100% of seeds exist in eval.
- Protocol codec ids are zero-padded (`C05`) while the codec config uses `C5`. C11 entries are recording devices or channels (e.g. `RN8P_bluetooth`), not codecs. The C7 (mp3+encodec) quality table does not map uniquely to a quality index, so only the condition name is kept.
- **Track 2 (SASV):** dev has 282,456 trials and 398 targets (1,184 enrollment utterances). Eval has 834,536 trials and 367 targets (1,098 utterances). Every trial file is in track 1. Target trials always match the speaker and nontarget trials never do. Every target has enrollment. A few targets have only 1–2 enrollment utterances. Enrollment utterances are **not** in track 1 and have no CM label, so they are kept in a separate enrollment manifest.
- **Not provided by the protocol, left `None`:** `language`, `attack_type` (TTS/VC/adversarial), `source_speaker_id`, `channel_count`, `noise_condition`. The README says ASVspoof 5 is based on Multilingual LibriSpeech but does not state the language. That still needs confirming from the database paper (arXiv 2502.08857), which was unreachable.
- `sample_rate = 16000` is declared by the README, and the **audit of the dev set confirms it**: all 140,950 track-1 and 1,184 enrollment files are 16 kHz, mono, FLAC/PCM_16 (`datasets/metadata/asvspoof5_dev_audio_audit.json`). Train and eval audio are not downloaded, so they are not yet verified.
- Dev durations: median about 7.0 s. The minimum is 0.06 s; 20 files are under 0.5 s and 1,832 under 4 s, and the short tail leans towards spoofs (1.5% of spoofs vs 0.6% of bona fide under 4 s).
- Dev silence ratio (seeded 2,000-file sample, median): bona fide 14.2% vs spoof 8.5%. This is a possible shortcut to control for.

### Experimental implications (constraints, not results)

1. **Codec robustness is purely out-of-domain.** Train and dev contain no codec conditions. Any codec or telephony augmentation used in training must be TrustVoice's own and documented as such.
2. **Quality-conditioned calibration (contribution D) cannot be tuned on the official dev set**, which has no degraded audio. We need a documented degraded copy of dev, simulated from dev audio. Eval must stay untouched.
3. **Leakage guard:** any sub-sampling of eval, such as a smaller eval for CPU-bound experiments, must group utterances by `codec_seed` so coded copies of one utterance stay together.
4. **Class imbalance:** train is 10.3% bona fide.
5. **Multilingual gap:** none of the verified datasets supply **Hindi synthetic speech**. IndicVoices gives genuine Hindi only. Multilingual spoof evaluation will need a separately sourced or generated Hindi spoof set, with its own ethics and licence review.

## 4. Storage plan

ASVspoof 5 is 142 GB. Decision: only the **dev set** (20 GB, 142,134 files, MD5-verified) plus the protocols are stored, at `$TRUSTVOICE_DATA_ROOT/ASVspoof5/`. The full release, including train and eval, needs a machine or volume with ≥200 GB.

## 5. Reproducing the manifests

```bash
python scripts/build_asvspoof5_manifest.py --protocol-dir $TRUSTVOICE_DATA_ROOT/ASVspoof5/protocols
TRUSTVOICE_ASVSPOOF5_PROTOCOLS=$TRUSTVOICE_DATA_ROOT/ASVspoof5/protocols pytest tests/test_asvspoof5.py
```

The generated CSVs (~220 MB) are gitignored. `datasets/metadata/asvspoof5_summary.json` is versioned.

## 6. Attribution and ethics

ODC-By §4.3 requires a notice when a Produced Work is used publicly: "Contains information from ASVspoof 5 (https://doi.org/10.5281/zenodo.14498691), which is made available under the ODC Attribution License."

Cite Wang et al., ASVspoof 2024 workshop, doi:10.21437/ASVspoof.2024-1. The ASVspoof README ethics section and the ISCA Code of Ethics apply to publications.

## 7. Second training corpus and Hindi strategy (proposal, awaiting owner approval)

**Problem.** The pretrained ASVspoof 5 AASIST reaches 15.1 % EER on ASVspoof 5 dev but 33.7 % on ASVspoof 2019 LA eval, where the 2019-trained AASIST gets 0.95 %. Training on one corpus does not generalise across corpora. No Hindi synthetic speech is in any dataset used so far.

**Proposal, in order. Nothing is downloaded until approved.**

1. **ASVspoof 2019 LA train as the second training corpus (no download, ODC-By). Implemented, not yet trained:** `finetune_cm.py --train2019-audio-dir/--train2019-protocol` (and `la2019_dev` validation). In the Kaggle notebook, `USE_LA2019 = True` downloads `LA.zip` (MD5 `30c98f11d8b2bc21f2c257bfd78bb5c5`, matching our local copy and the Zenodo record), keeps train, dev and protocols, and trains into a separate run folder. On-disk check: train 2,580 bona fide / 22,800 spoof, dev 2,548 / 22,296, attacks A01–A06. It is already on disk (25,380 files, attacks A01–A06). Fine-tune on ASVspoof 5 train + 2019 LA train, then evaluate on ASVspoof 5 dev and 2019 LA eval (attacks A07–A19, disjoint from both training sets). This directly tests whether the cross-corpus collapse shrinks. It needs a 2019 LA reader in `finetune_cm.py`, and the 2019 train audio (about 2.5 GB of FLAC) added to the Kaggle notebook as a private dataset, or streamed from Zenodo.
2. **In-the-Wild as a held-out real-world test (CC BY-SA 4.0 per authors' card).** It is for evaluation only, never training, so it stays an honest generalisation check (Week 3 objective 6). Resolve the Apache-vs-CC BY-SA discrepancy before redistributing anything derived from it.
3. **Hindi pilot: IndicSynth Hindi (spoof, CC BY-NC 4.0) + Kathbath Hindi (bona fide, CC BY 4.0, gated).** IndicSynth's spoofs are made from IndicSUPERB speakers, so the genuine and synthetic sides share speakers and recording conditions. That reduces (but does not remove) dataset shortcuts. Plan:
   - first evaluate the current detector on a seeded, speaker-disjoint Hindi subset (a few parquet shards, not all 56 GB), as the Hindi "before" number;
   - only then decide whether Hindi data goes into training;
   - controls: per-generator results (XTTS v2 / FreeVC24; Hindi has no VITS clips), the same silence and duration checks as for ASVspoof 5.
   - **Spoof side done** (`scripts/indicsynth_pilot.py`, `experiments/hindi/indicsynth_pilot/`): 400 clips from 8 row groups on 8 shards, seed 1234, through the app's own analysis path. The app calls **15.3 % [8.5, 22.6]** of Hindi synthetic speech "likely synthetic", **84.5 %** "inconclusive" and 0.25 % [0.0, 0.8] "likely genuine". FreeVC24 12.5 %, XTTS v2 18.0 % detected. The ASVspoof 5 `dev_report` reference is 75.7 % detected. Intervals over target speakers (26; XTTS v2 sample has only 4, so its interval is wide). Clips are 24 kHz, median 5.9 s; 21.8 % are routed to the phone-band calibration. Few Hindi fakes pass as genuine, but most are left undecided. Whether real Hindi voices are also mostly "inconclusive", or flagged, needs the Kathbath side.
4. **MLAAD v12 (CC BY-NC 4.0, gated): Indian-language test set, evaluation only.** The language list is confirmed (see the table): 38 TTS models across 11 Indian languages, including recent Indian-built Hindi models. `scripts/mlaad_indian_pilot.py` samples 20 clips per model and scores them through the app path, per language and per model. Not used for training: the licence is research-only, and training a product model on it needs the authors' commercial licence.

**Licence consequences the owner must decide on:**
- IndicSynth and MLAAD are **non-commercial** (CC BY-NC 4.0). Models trained on them would be fine for research. Using such a model in a commercial TrustVoice product needs legal review. Keeping NC data in evaluation only avoids most of that.
- In-the-Wild (CC BY-SA 4.0) and ASVspoof 2021 DF (ODbL 1.0) are **share-alike**. Redistributing derived datasets would carry the same terms.
- Gated sets (Kathbath, MLAAD, IndicVoices) need the owner's Hugging Face account to accept the terms. A read token then goes into Kaggle or the environment as a secret, never into the repo.
- None of this is legal advice. The verified facts above are licence names from official records and cards.
