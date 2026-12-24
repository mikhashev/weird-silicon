#!/usr/bin/env bash
# Stage 3 CPU chain (Mike team chat 191: «Да» на CPU-цепочку): manifest with hashes, features train and val,
# judge (B) on the CPU. Nothing here reads the test part except hashing its files (section 4); no GPU.
# Run from speech-in-bitstream/ with PY = the project's Python and D = the data build directory.
set -euo pipefail
: "${PY:?set PY}" "${D:?set D}"
export CUDA_VISIBLE_DEVICES=-1
ROOT="$D/speech_commands"
K="$D/kws"
mkdir -p "$K/feats" "$K/judge" results/kws/logs
"$PY" scripts/kws_manifest.py --root "$ROOT" --out results/kws/manifest.json --hashes-out "$K/file_hashes.txt" \
  2>&1 | tee results/kws/logs/manifest.log
for part in train val; do
  "$PY" scripts/kws_features.py --root "$ROOT" --manifest results/kws/manifest.json --part "$part" \
    --out "$K/feats" --hashes "$K/file_hashes.txt" 2>&1 | tee "results/kws/logs/features_$part.log"
done
cp "$K/feats/train_meta.json" "$K/feats/val_meta.json" results/kws/
"$PY" scripts/kws_judge_b.py --feats "$K/feats" --out "$K/judge" --device cpu 2>&1 | tee results/kws/logs/judge_b.log
cp "$K/judge/judge_b.json" results/kws/
sha256sum "$K/judge/judge_b_W.npy" "$K/judge/judge_b_b.npy" | sed "s#$K/##" > results/kws/judge_b_weights.sha256
echo CPU_CHAIN_DONE
