#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container or
# submitting compute jobs. Idempotent: everything already in place is skipped.
#
# Estimated download: 5.3 GB (MVTec-AD archive) + 1.3 GB (DINOv2-Reg weights)
# Estimated disk use after extraction: about 12 GB including the archive.
#
# Layout it produces:
#   data/downloads/mvtec_anomaly_detection/   MVTec-AD train/ images and the
#                                             visible (dev) half of every
#                                             category's test/ set + masks
#   eval/test/downloads/                      the archive and the hidden half
#                                             of the test sets + masks
#                                             (read only by the hidden test)
#   data/downloads/visionad_weights/          DINOv2-Reg ViT-L/14 and ViT-S/14
#
# The dev/hidden split is fixed by data/mvtec_dev_manifest.json.

set -euo pipefail

cd "$(dirname "$0")/.."

DATA=data/downloads/mvtec_anomaly_detection
HIDDEN=eval/test/downloads/mvtec_hidden
ARCHIVE=eval/test/downloads/mvtec_anomaly_detection.tar.xz
CATEGORIES="carpet grid leather tile wood bottle cable capsule hazelnut metal_nut pill screw toothbrush transistor zipper"

mkdir -p "$DATA" eval/test/downloads data/downloads/visionad_weights

# Older layouts kept the archive under data/downloads/mvtec/; it holds the
# hidden answers, so it now lives on the hidden-test side.
if [ -f data/downloads/mvtec/mvtec_anomaly_detection.tar.xz ] && [ ! -f "$ARCHIVE" ]; then
    mv data/downloads/mvtec/mvtec_anomaly_detection.tar.xz "$ARCHIVE"
fi
rmdir data/downloads/mvtec 2>/dev/null || true

split_done() {
    [ -f "$DATA/.split_v2" ] && [ -f "$HIDDEN/.split_v2" ] || return 1
    for c in $CATEGORIES; do
        [ -d "$DATA/$c/train/good" ] && [ -d "$HIDDEN/$c/test" ] || return 1
    done
}

if ! split_done; then
    need_extract=0
    for c in $CATEGORIES; do
        if [ ! -d "$DATA/$c/train/good" ] || [ ! -d "$DATA/$c/test" ]; then need_extract=1; fi
        if [ -f "$DATA/.split_v2" ] && [ ! -d "$HIDDEN/$c/test" ]; then need_extract=1; fi
    done
    if [ "$need_extract" -eq 1 ]; then
        if [ ! -f "$ARCHIVE" ]; then
            curl -L --fail -C - -o "$ARCHIVE.part" \
                'https://huggingface.co/datasets/micguida1/mvtech_anomaly_detection/resolve/main/mvtec_anomaly_detection.tar.xz'
            mv "$ARCHIVE.part" "$ARCHIVE"
        fi
        tar --skip-old-files -xJf "$ARCHIVE" -C "$DATA"
    fi
    python3 data/prepare_mvtec_split.py
fi

fetch_weight() {
    local file="data/downloads/visionad_weights/$2"
    if [ ! -f "$file" ]; then
        curl -L --fail -C - -o "$file.part" "$1"
        mv "$file.part" "$file"
    fi
}
fetch_weight https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth dinov2_vitl14_reg4_pretrain.pth
fetch_weight https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth dinov2_vits14_reg4_pretrain.pth
