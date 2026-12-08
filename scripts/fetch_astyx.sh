#!/usr/bin/env sh
# Download the Astyx HiRes2019 radar-camera dataset into data/raw/astyx_hires2019
set -e
DEST="$(dirname "$0")/../data/raw"
TMP="$(mktemp -d)"
mkdir -p "$DEST"
git clone --depth 1 https://github.com/under-the-radar/radar_dataset_astyx.git "$TMP/astyx"
rm -rf "$DEST/astyx_hires2019"
mv "$TMP/astyx/dataset_astyx_hires2019" "$DEST/astyx_hires2019"
rm -rf "$TMP"
echo "Astyx HiRes2019 ready in $DEST/astyx_hires2019"
