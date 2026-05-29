#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 5.31 GB
# Estimated disk usage after extraction: about 11 GB including archives
#
# This script is workspace-local and self-contained. It writes fetched
# resources under data/downloads/ or ignored method weight paths so a fresh
# clone can reproduce the benchmark without any pre-placed local caches.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads/mvtec
mkdir -p data/downloads/mvtec_anomaly_detection
mkdir -p method/VisionAD/Dinomaly/backbones/weights

mvtec_archive=data/downloads/mvtec/mvtec_anomaly_detection.tar.xz
if [ ! -f "$mvtec_archive" ]; then
    curl -L --fail -C - \
        -o "$mvtec_archive" \
        'https://huggingface.co/datasets/micguida1/mvtech_anomaly_detection/resolve/main/mvtec_anomaly_detection.tar.xz'
fi

missing_mvtec=0
for category in carpet grid leather tile wood bottle cable capsule hazelnut metal_nut pill screw toothbrush transistor zipper; do
    if [ ! -d "data/downloads/mvtec_anomaly_detection/${category}" ]; then
        missing_mvtec=1
    fi
done

if [ "$missing_mvtec" -eq 1 ]; then
    tar --skip-old-files -xJf "$mvtec_archive" -C data/downloads/mvtec_anomaly_detection
fi

if [ ! -f method/VisionAD/Dinomaly/backbones/weights/dinov2_vits14_reg4_pretrain.pth ]; then
    curl -L --fail -C - \
        -o method/VisionAD/Dinomaly/backbones/weights/dinov2_vits14_reg4_pretrain.pth \
        https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth
fi
