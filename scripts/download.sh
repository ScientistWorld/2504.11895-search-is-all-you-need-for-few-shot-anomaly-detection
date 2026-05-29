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
# Estimated total download size: 0.63 GB
# Estimated disk usage after extraction: about 1.18 GB
#
# This script is workspace-local and self-contained. It writes fetched
# resources under data/downloads/ or ignored method weight paths so a fresh
# clone can reproduce the benchmark without any pre-placed local caches.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads/mvtec
mkdir -p data/downloads/mvtec_anomaly_detection
mkdir -p method/VisionAD/Dinomaly/backbones/weights

if [ ! -f data/downloads/mvtec/capsule.tar.xz ]; then
    curl -L --fail -C - \
        -o data/downloads/mvtec/capsule.tar.xz \
        'https://www.mydrive.ch/shares/150454/e0ce6dd74eb150f46c0d98131b3703f2/download/420937454-1629958872/capsule.tar.xz'
fi

if [ ! -f data/downloads/mvtec/bottle.tar.xz ]; then
    curl -L --fail -C - \
        -o data/downloads/mvtec/bottle.tar.xz \
        'https://www.mydrive.ch/shares/150452/132a93367fb17cdf968dfb5c4013f6e7/download/420937370-1629958698/bottle.tar.xz'
fi

if [ ! -d data/downloads/mvtec_anomaly_detection/capsule ]; then
    tar -xJf data/downloads/mvtec/capsule.tar.xz -C data/downloads/mvtec_anomaly_detection
fi

if [ ! -d data/downloads/mvtec_anomaly_detection/bottle ]; then
    tar -xJf data/downloads/mvtec/bottle.tar.xz -C data/downloads/mvtec_anomaly_detection
fi

if [ ! -f method/VisionAD/Dinomaly/backbones/weights/dinov2_vits14_reg4_pretrain.pth ]; then
    curl -L --fail -C - \
        -o method/VisionAD/Dinomaly/backbones/weights/dinov2_vits14_reg4_pretrain.pth \
        https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth
fi
