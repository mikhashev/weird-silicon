# Stage 2 pre-registration: a speech post-filter run by a stock H.264 decoder

Draft 1, 2026-12-24. Written before any stage 2 code or data. Frozen by a commit before any script reads speech or noise data. What is chosen later on training and validation data (the graph, the training settings, the median window) enters as dated notes at the end, all before step 2.7, the only reading of the test part; nothing above is edited after the freeze.

Stage 1 is `feasibility.md`. Plan: `autoresearch-win-rtx/docs/speech-in-bitstream-plan-2026-12-24.md`, draft 3, section 4.

## 1. Question

Can a network that a stock H.264 decoder computes (two inputs per neuron, integer weights, uint8 activations, 32 B-frames) remove noise from speech better than a linear filter of the same reach, on speakers and noises it never saw?

## 2. Scenario and signal path

The receiver builds the stream (team chat 69, 72, Mike 76). Noisy speech reaches the receiver as ordinary audio (Opus over the network, or the microphone). The network, 32 B-frames, arrives once and is kept.

1. Receiver: noisy 16 kHz mono → STFT (Hann, 256 points, hop 160: 129 bins, 10 ms frames).
2. Log-magnitude in dB relative to the maximum of this 2.24 s block, clipped to [−80, 0] dB, quantised to uint8 (step 0.314 dB). Frames run along x, bins along y.
3. Packed into the input tile of an I_PCM IDR frame (1536×512, tiles of 256 with 16-pixel padding; 224 frames × 129 bins used, other pixels 0). The saved B-frames are appended.
4. The decoder computes the network. The output tile of the last frame holds a mask `m` in uint8.
5. Receiver: `m / 255` times the noisy STFT, inverse STFT with the noisy phase, overlap of consecutive blocks by plain concatenation of 224-frame blocks (block edges are reported, not hidden).

Only step 4 runs in the decoder. Steps 1–3 and 5 are timed and reported separately.

## 3. Data

- **Speech:** LibriSpeech (CC BY 4.0, OpenSLR 12). Training and validation: `dev-clean` (40 speakers), split by speaker 30 / 10 with seed 20261224. Test: `test-clean` (40 speakers), 10 utterances a speaker chosen by seed before any test file is read. Speakers of the three parts are disjoint by construction.
- **Noise:** the `noise` part of MUSAN (CC BY 4.0, OpenSLR 17), split by file 70 / 15 / 15 % with the same seed; no noise file appears in two parts. (Pending Mike: the MUSAN download, see section 10.)
- **Mixing:** training SNR uniform in [−5, 15] dB; validation and test at fixed 0, 5 and 10 dB. Each test utterance gets one noise excerpt per SNR, chosen by seed.
- A manifest (`data/manifest.json`) lists every file with its SHA-256, part and role, written before training. The test part is read once, in step 2.7.

## 4. The network

Constraints of the carrier (stage 1, `feasibility.md` §2): 32 B-frames; 12 channels as tiles; each output channel reads two pictures from the DPB, each through one integer shift (and optionally from another tile); weights integers in [−48, 48] with `log2_weight_denom = 4`; offsets in [−128, 127] and equal in L0 and L1; activations uint8; at most 8 reference pictures.

- The graph (which pictures, tiles and shifts each layer reads) is chosen in step 2.2 on train and validation only, starting from upstream's `build_resnet32_graph` pattern, and is recorded as a dated note before step 2.7. The receptive field of the frozen graph (frames × bins) is printed then.
- Target: the ideal ratio mask `sqrt(|S|² / (|S|² + |N|²))`, in uint8.
- Training: float pre-training, then quantisation-aware training through the exact integer arithmetic of `sim_b_frame` with a straight-through estimator, as upstream's `train_resnet32.py` does. Loss: mean squared error between the predicted and the ideal mask, weighted by the noisy magnitude. CPU only. Learning rate, steps and the depth-drift fix (stage 1 §3.2) are chosen on validation; the chosen values are written here as a dated note before step 2.7.
- Seeds: 3 training seeds. The test reports each seed and their mean; the decision uses the mean.

## 5. Baselines (all fitted on the same training data, chosen on the same validation data)

- **(A) Noisy input**, unchanged.
- **(B) Linear filter of the same reach** (the judge): a 2D linear convolution on the same uint8 log-magnitude input, with a window equal to the frozen graph's receptive field (frames × bins, thousands of taps, not 1,152; team chat 70), plus a bias, its output clipped to [0, 1] as a mask. Fitted by least squares on the training mixtures.
- **(C) Median filter** on the log-magnitude, window chosen on validation, used as a mask the same way.
- **(D) A classical spectral noise suppressor** (Wiener with a minimum-statistics noise estimate), for orientation only.
- **Ceiling:** the oracle ideal ratio mask in uint8.

## 6. Exactness

For every test input the compiled stream is decoded by FFmpeg 8.1.2 (software `h264`) and all 33 frames must equal the simulator's byte for byte. For 50 test inputs, chosen by seed, the same is checked on NVDEC (`h264_cuvid -fps_mode passthrough`) and in desktop Chrome WebCodecs. On a mismatch the plan's arbiter applies (draft 3, step 2.5): if the decoders agree with each other and not with the simulator, the fault is ours.

## 7. Metrics and test

- SI-SDR (after compensating any delay of the path) and STOI (pystoi, MIT) on every test mixture, against the clean utterance.
- Unit of the test: the speaker. Per speaker, the mean over its utterances and SNRs of (network − baseline B).
- Test: paired sign-flip permutation over the 40 speakers, all 2^40 sign patterns approximated by 100,000 random ones with seed 20261224, one-sided for "network better", for SI-SDR; the same for STOI two-sided.

## 8. Outcomes (decided now)

Condition for every outcome: section 6 holds on all test inputs (otherwise the result is "the network does not run exactly in the decoder" and stops there).

- **Success:** mean Δ SI-SDR over (B) ≥ +0.5 dB with p ≤ 0.05, and mean STOI not below max(noisy input, B) − 0.005.
- **Worse:** mean Δ SI-SDR ≤ −0.5 dB with p ≤ 0.05, or STOI significantly below (B).
- **No difference / inconclusive:** everything else, with the reason written out.

Reported in every outcome: per SNR and per noise kind, (C), (D) and the ceiling; the three seeds; time per step of section 2 on the desktop and, if Mike runs the page again, on a phone; bytes on the wire (the network once; per message, the Opus audio only).

## 9. What this does not test

TTS and translation (no-go on this carrier, `feasibility.md` §5); a self-contained file without our client (58–71 times Opus); Telegram playback; energy use; phones other than the two iPhones of stage 1.

## 10. Open before the freeze

- **MUSAN download (Mike).** The MUSAN archive at OpenSLR 17 holds music and speech as well as noise and is about 11 GB as one file (to be checked before downloading); only its `noise` part is kept. LibriSpeech `dev-clean` and `test-clean` are about 0.7 GB together.
- The graph, the training settings and the median window: chosen on validation and written here as dated notes before the freeze.
- Review by Anti, Zcode and Johnny.

## Changes after the freeze

None yet.
