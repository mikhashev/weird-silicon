# Stage 3 pre-registration: spoken words recognised by a stock H.264 decoder (keyword spotting)

Draft 1, 2026-12-24 (Mike, team chat 118, 120, 123: the goal is "audio → text"; keyword spotting first). Not frozen. Nothing here has been run. Stage 2 (the speech post-filter) is closed with a negative result (section 9).

## 1. Question

Can a network that a stock H.264 decoder computes turn one second of speech into one of a small set of words better than a linear classifier that sees the same input?

## 2. Signal path (the receiver builds the stream, as in stage 2)

1. Receiver: 1 s of 16 kHz mono (padded or cut to 16,000 samples) → log-mel spectrogram: 40 mel bands, 25 ms windows, 10 ms hop (98 frames), dB relative to the clip maximum, clipped to [−80, 0] dB, uint8.
2. Packed into the input tile of an I_PCM frame (frames along x, mel bands along y, edge replication as in stage 2), the saved B-frames appended.
3. The decoder computes the network. In the last frame, one output region per word holds that word's score (uint8).
4. Receiver: reads the scores and prints the word with the highest one ("silence" and "unknown" are words too).

Only step 3 runs in the decoder; steps 1, 2 and 4 are timed and reported separately.

## 3. The carrier is larger than upstream's network (to be checked first, step 3.0)

Upstream's network uses one weight pair per channel tile: 12 channels × 32 frames × 3 = 1,152 parameters. The bitstream allows more, and this is what a classifier needs (a weight that depends on position, not only on the channel):
- a B slice carries its own `pred_weight_table` with up to 32 entries in each list (`num_ref_idx_active` up to 32), and `ref_pic_list_modification` can point several entries at the same picture with different weights;
- every macroblock chooses its own `ref_idx`, so different 16×16 blocks of one frame can use different weights;
- a frame can be cut into many slices, each with its own table.

So position-dependent weights at 16×16 granularity are syntactically possible, and the parameter count of a 32-frame network could reach tens of thousands. **None of this has been tested on a decoder.** Step 3.0 checks it with synthetic streams (no training, no speech): many slices per frame, 32 weighted entries per list aliasing one picture, per-macroblock `ref_idx`; decoded by FFmpeg (software), NVDEC (`-fps_mode passthrough`), desktop Chrome and the two iPhones of stage 1 (page v3), each bit-exact against the simulator or reported as failing. The answer fixes how many parameters the network may have; it is written as a dated note before any training.

## 4. Data

- **Google Speech Commands v2** (CC BY 4.0; `speech_commands_v0.02.tar.gz`, 2,428,923,189 bytes by Content-Length; download needs Mike's word). The standard 12-class task: yes, no, up, down, left, right, on, off, stop, go, plus "silence" (excerpts of the background-noise files) and "unknown" (the other 25 words).
- Splits: the official `validation_list.txt` and `testing_list.txt` (they separate speakers by a hash of the speaker id); everything else is training. The test part is read once, in the final step.
- A manifest with the SHA-256 of every file, written before training.

## 5. The network and the judge

- The graph (layers, pooling, how the word scores are read) is designed on training and validation data only, within what step 3.0 allows, and recorded as a dated note before the test.
- Pooling over the spectrogram is a tree of averages with shifts 1, 2, 4, … (a 2-input neuron averages a picture with its shifted copy); position-dependent weights, if step 3.0 allows them, make per-word templates possible.
- Training: float, then QAT through the exact integer arithmetic (STE), cross-entropy on the word scores; on the GPU (it runs beside other jobs; the card queue is checked first); 3 seeds.
- **Judge (B): multinomial logistic regression on the same uint8 input** (all 40 × 98 values and a bias), ridge weight chosen on validation. A linear classifier is also what the decoder computes if the network has no clipping in use, so "better than (B)" means the non-linearity helps.
- For orientation, not a judge: published small keyword spotters on the same task (accuracies and parameter counts with their sources, read at source before they are cited).

## 6. Exactness

As stage 2: every test clip through the compiled stream on FFmpeg, bit-exact against the simulator on all frames; a sample on NVDEC and in Chrome; the arbiter of plan step 2.5 on a mismatch.

## 7. Metric and test

- Top-1 accuracy on the official test list.
- Unit of the test: the speaker. Per speaker, d = accuracy of the network − accuracy of (B) over that speaker's test clips, mean over the 3 seeds; sign-flip permutation over speakers, 100,000 patterns, p = (1 + count) / (N + 1), p_better and p_worse.

## 8. Outcomes (decided now)

- **Success:** mean d ≥ +5 percentage points with p_better ≤ 0.05.
- **Worse:** mean d ≤ −5 points with p_worse ≤ 0.05.
- **No difference / inconclusive:** everything else.

Reported in every outcome: accuracy per word, the confusion matrix, the three seeds, (B), the parameter count used, time per step on the desktop and on a phone, bytes on the wire (the network once).

## 9. Stage 2, closed

Speech post-filter in the decoder, step 2.2 on validation, seed 0: the ideal-ratio-mask target gave at best +0.34 dB SI-SDR over the noisy input (four settings), the clean-log-magnitude target −0.38 dB at best (even the linear filter fell to −2.98 dB there), the reserve with a frequency channel about +0.1 dB; the linear 14 × 14 judge gave +0.72 dB. Upstream's 1,152-parameter graph does not beat a linear filter of its reach as a speech mask. The test part of stage 2 was never read. (Stage 2 PREREG, dated notes 1–2; logs in `~/.dpc/build/speech-data/runs22`.)

## 10. Open

- Mike: the Speech Commands download (2.4 GB).
- Review by Anti, Zcode and Johnny.
- Step 3.0 before anything else.
