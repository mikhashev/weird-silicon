# Stage 3 pre-registration: spoken words recognised by a stock H.264 decoder (keyword spotting)

Draft 3c, 2026-12-24 (draft 1 `fb7e98c`, draft 2 `ed8ec95`, draft 3b `8e3c114`; reviews: Johnny team chat 126 and 164, Anti 127 and 146, Zcode 130–131 and 148; data numbers and parameter budget filled before this review round so it is read once) (Mike, team chat 118, 120, 123: the goal is "audio → text"; keyword spotting first). Not frozen; step 3.0 and 3.0b are run (section 3), the data is downloaded (section 4), no speech has been read and no network trained. Stage 2 (the speech post-filter) is closed with a negative result (section 9).

## 1. Question

Can a network that a stock H.264 decoder computes turn one second of speech into one of a small set of words better than a linear classifier that sees the same input?

## 2. Signal path (the receiver builds the stream, as in stage 2)

1. Receiver: 1 s of 16 kHz mono → exactly 16,000 samples: a shorter clip is padded with zeros at the end, a longer one keeps its first 16,000 samples; "silence" excerpts are cut at 16,000 samples by construction → log-mel spectrogram: 40 mel bands, 25 ms windows (400 samples), 10 ms hop (160 samples), no centring, only full windows: 1 + (16,000 − 400) // 160 = **98 frames** (a centred STFT would give 101; the feature code prints the frame count, and anything but 98 means the code does not follow this convention; team chat 164), power in dB on a **fixed reference** (0 dB = full scale of the int16 input, not the clip's own maximum), clipped to [−80, 0] dB with an eps floor, uint8. A fixed reference keeps loudness a feature (Warden §5.5: the clips are cut around the loudest one-second window and the quiet ones are dropped, so absolute level carries signal, team chat 148) and gives "silence" a low, non-degenerate image instead of a full-scale one.
2. Packed into the input tile of an I_PCM frame (frames along x, mel bands along y, edge replication as in stage 2), the saved B-frames appended.
3. The decoder computes the network. In the last frame, one output region per word holds that word's score (uint8).
4. Receiver: reads the scores and prints the word with the highest one ("silence" and "unknown" are words too).

Only step 3 runs in the decoder; steps 1, 2 and 4 are timed and reported separately.

## 3. The carrier is larger than upstream's network (to be checked first, step 3.0)

Upstream's network uses one weight pair per channel tile: 12 channels × 32 frames × 3 = 1,152 parameters. The bitstream allows more, and a classifier needs it (a weight that depends on position, not only on the channel). What is known (team chat 127, 130, 131):
- the weight table (`pred_weight_table`) is in each **slice header** (ITU-T H.264 7.3.3), not in the PPS, so every slice of a frame carries its own table; `h264_codec.py` already writes one table per slice and has no assert on the list length;
- every macroblock chooses its own `ref_idx` inside a slice; the demo stream already does this (each of the 12 tiles uses its own pair of entries, 256 macroblocks each; Zcode's parser);
- for frame pictures the list holds at most **16 entries** (`num_ref_idx_active_minus1` 0..15; 32 only for field pictures). FFmpeg 8.1.2 accepts 16 entries and refuses 17 or more (`libavcodec/h264_parse.c:235`). The 16 entries do **not** need 16 different pictures in the DPB: a valid `ref_pic_list_modification` aliases one picture into every slot, and one IDR in the DPB is enough with a clean log (team chat 146, 148; the earlier claim that each entry needs its own picture, team chat 130, was wrong);
- entries of one list may point at the same picture with different weights (`ref_pic_list_modification`), which is how upstream aliases one picture.

So position-dependent weights at 16×16 granularity are possible within a slice, and more slices per frame (one per macroblock row) multiply the number of tables. The decoder clips only the final value after the shift, not the weighted sum before it (team chat 148).

**Step 3.0 (team chat 140, 141; `scripts/step30.py`, `d64cec3`).** One B-frame with 16 entries per list, 16 slices and a per-macroblock `ref_idx`, bit-exact on FFmpeg software, NVDEC (`h264_cuvid`) and Chrome WebCodecs and both iPhones. Two gaps the reviewers found (team chat 146, 148): all 16 slices shared one weight table, and the `-hwaccel cuda` run had silently fallen back to the CPU.

**Step 3.0b (`scripts/step30b.py`, `afa571f`).** A B-frame where **every one of the 16 slices carries a different weight table** (16/16 distinct), weights include negatives, motion vectors are non-zero and only 4.5 % of pixels saturate (246/256 output blocks differ). Bit-exact against the simulator on FFmpeg software, NVDEC `h264_cuvid -fps_mode passthrough`, NVDEC `-hwaccel cuda -threads 4` **confirmed running on the GPU** (`NVDEC capabilities`, `pix_fmt: cuda`, no silent fallback; above ~10 threads `-hwaccel cuda` fails with 16 entries, team chat 148), desktop Chrome WebCodecs (hardware NV12, software I420) and an iPhone (Safari, all three WebCodecs modes, team chat 150; the stream it decoded has the same sha256 as `phone30/step30b.h264`). The carrier holds about 32,000 parameters with a distinct table per slice on every decoder we have.

So a 32-frame network may use many more than 1,152 parameters (16 entries × many slices × 32 frames), and every decoder holds a distinct table per slice.

A note on what the output can hold (team chat 126, 130): every pixel of the last frame is computed, so the output is not the limit; the limit is the number of weights. Keyword spotting needs 12 numbers per run, which is why it is the first "audio → text" task to try; a phrase-level transcription needs a sequence and models of millions of weights (Whisper tiny: 39 M).

## 4. Data

- **Google Speech Commands v2** (CC BY 4.0; `speech_commands_v0.02.tar.gz`, 2,428,923,189 bytes, SHA-256 `af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58` computed here, no checksum published; downloaded and extracted, team chat Mike "качай пока"). The 12-class task of Warden (2018, arXiv:1804.03209, §7.1, read at source): the ten words **yes, no, up, down, left, right, on, off, stop, go**, plus **"unknown"** (clips of the other 25 words) and **"silence"** (1 s excerpts of the background-noise files). Warden §7.1: "The testing is then done by providing equal numbers of examples for each of the twelve categories" (~8.3 % each); the exact counts, the unknown pool and the split hash are in the TensorFlow code, not the paper, so the rule below is this project's, built on the official lists.
- **Splits = the official `validation_list.txt` and `testing_list.txt`; everything else is training.** Checked on the extracted files (names only, no audio): speakers are disjoint across the three parts — train 2,112, validation 256, test 250 speakers, zero overlap (the lists hash the speaker id, the part before `_nohash_`). The test part is read once, in the final step.
- **Balancing (this project's rule, seed 20261224).** Test: each of the 12 classes is subsampled to **396 clips** (the smallest target-word count in `testing_list.txt`; measured target counts 396–425, unknown pool 6,931), so the test is balanced at 12 × 396 = 4,752 (Warden's "equal numbers"). Validation the same, to the smallest validation target count (350; unknown pool 6,278). "unknown" is drawn from the 25 non-target words' clips of that list; "silence" (below) likewise. Training draws classes with equal probability, so the large unknown pool does not dominate.
- **"silence" has no speaker:** it comes from the six noise WAVs of `_background_noise_/` (the seventh entry is a README). Each file is cut by time — first 80 % train, next 10 % validation, last 10 % test — so no second of noise is in two parts; 1 s excerpts are drawn from each part with the seed.
- A manifest with the SHA-256 of every file (and the chosen balanced subsets), written before training. Beside the per-speaker test, the unbalanced accuracy over the full `testing_list.txt` (11 classes — it has no "silence") is reported for comparability with the literature.

## 5. The network and the judge

- **Parameter budget (from step 3.0, measured).** Position-dependent weights hold on every decoder, so a layer (one B-frame) may carry up to 16 entries in each reference list in each slice header, and a frame may have many slices. On a 768×256 input (48×16 = 768 macroblocks) with one slice per macroblock row (16 slices), one frame carries up to 16 slices × (16 + 16) entries × (weight, offset) = 1,024 trained numbers; over 32 frames that is up to **~32,000 parameters** (versus upstream's 1,152). The network is designed inside this budget.
- The graph (how the 98×40 input is pooled and how the 12 class scores are read from the last frame) is designed on training and validation data only, and its exact parameter count is recorded as a dated note before the test. The starting design: a tree of average-pooling B-frames with shifts 1, 2, 4, … (a 2-input neuron averages a picture with its shifted copy) collapses the 98 frames, then position-dependent weights in the later frames act as a per-word template, and 12 fixed regions of the last frame hold the class scores.
- Training: float, then QAT through the exact integer arithmetic (STE), cross-entropy on the word scores; on the GPU (it runs beside other jobs; the card queue is checked first); 3 seeds.
- **Judge (B): multinomial logistic regression on the same uint8 input** (all 40 × 98 values and a bias: 47,052 position-dependent weights, a full linear template of each word; stronger than any linear convolution, team chat 127), ridge weight chosen on validation. "Better than (B)" means the decoder's network beats a full linear template on held-out speakers; it does not by itself say why. With clipping unused the decoder computes a *structured* linear map (two inputs per neuron, fixed connections, fewer weights than (B)), so a gain can come from the non-linearity (clipping, rounding) or from the structure acting as a prior (team chat 164). Reported, not tested: the validation accuracy of the same trained network in the simulator with clipping switched off; a small drop means the gain is structure, not non-linearity.
- For orientation, not a judge: published small keyword spotters on the same task (accuracies and parameter counts with their sources, read at source before they are cited).

## 6. Exactness

As stage 2: every test clip through the compiled stream on FFmpeg software, bit-exact against the simulator on all frames; a sample on NVDEC (`h264_cuvid -fps_mode passthrough`, or `-hwaccel cuda` only when the log confirms it ran on the GPU — no silent CPU fallback, team chat 148) and in Chrome; the arbiter of plan step 2.5 on a mismatch.

## 7. Metric and test

- Top-1 accuracy on the official test list. A word's score is the sum of the pixels of its output region (an exact integer). The network's answer is the word with the highest score; **a tie at the top counts as a wrong answer** in every accuracy and in d (stricter than a fixed class order: (B) is float and does not tie, so a tie-break would hand the network free guesses); the share of tied test clips is printed, and beside it, not tested, the accuracy with ties broken by the class order of section 4 (team chat 164).
- Unit of the test: the speaker, on the **balanced test subset** (the 11 speech classes × 396 = 4,356 clips; "silence" has no speaker and is left out). Per speaker, d = accuracy of the network − accuracy of (B) over that speaker's clips in the subset, mean over the 3 seeds; the mean d is the simple unweighted mean over the speakers with at least one clip in the subset (their number is written in the manifest). Sign-flip permutation over those speakers, 100,000 patterns, p = (1 + count) / (N + 1), p_better and p_worse. Reported beside it, not tested: the balanced 12-class accuracy (with "silence"; labelled: the 396 test "silence" clips are cut from 39.9 s of noise, so each second is reused about 10 times and they are about 40 independent samples, not 396, team chat 164), and the unbalanced accuracy over the full `testing_list.txt` (its 11 classes, no "silence") for comparability.

## 8. Outcomes (decided now)

- **Success:** mean d ≥ +5 percentage points with p_better ≤ 0.05.
- **Worse:** mean d ≤ −5 points with p_worse ≤ 0.05.
- **No difference / inconclusive:** everything else.

Reported in every outcome: accuracy per word, the confusion matrix, the three seeds, (B) with its ridge weight and its validation accuracy printed beside its test accuracy (47,052 weights is close to the number of training clips, so the strength of (B) is a choice made on validation, team chat 164), the parameter count used (the network has fewer parameters than (B): at most 32,768 against 47,052, so a gain is not bought with capacity), time per step on the desktop and on a phone, bytes on the wire (the network once).

## 9. Stage 2, closed

Speech post-filter in the decoder, step 2.2 on validation, seed 0: the ideal-ratio-mask target gave at best +0.34 dB SI-SDR over the noisy input (four settings), the clean-log-magnitude target −0.38 dB at best (even the linear filter fell to −2.98 dB there), the reserve with a frequency channel about +0.1 dB; the linear 14 × 14 judge gave +0.72 dB. Upstream's 1,152-parameter graph does not beat a linear filter of its reach as a speech mask. The test part of stage 2 was never read. (Stage 2 PREREG, dated notes 1–2; logs in `~/.dpc/build/speech-data/runs22`.)

## 10. Open

- Reviewed by Anti (team chat 146), Zcode (148) and Johnny (164); their fixes applied in drafts 3b and 3c. Step 3.0b is closed on every decoder, iPhone included (team chat 150).
- Next: freeze on Mike's word, then train on Mike's separate word. The graph inside the 32,768 budget is designed on training and validation data and recorded as a dated note before the test (section 5).
