#!/usr/bin/env bash
set -e

cd /data/chloe/embodied-pilot
trap 'pilot_status=$?; echo "$pilot_status" > logs/assets_download.exit' EXIT

source activate_pilot.sh
mkdir -p downloads sim-data

if [ -e sim-data/assets ]; then
    echo "资产目录已经存在，请先检查其内容。"
    exit 2
fi

curl -fL --retry 5 -C - \
  -o downloads/og_assets_1_1_0.tar.gz \
  https://storage.googleapis.com/gibson_scenes/og_assets_1_1_0.tar.gz

echo "[CHECK] Checking archive"
tar -tzf downloads/og_assets_1_1_0.tar.gz > logs/assets_filelist.txt

mkdir -p sim-data/assets.partial
tar -xzf downloads/og_assets_1_1_0.tar.gz \
  --strip-components=1 \
  --no-same-owner \
  -C sim-data/assets.partial

test -f sim-data/assets.partial/models/background/sky.jpg
mv sim-data/assets.partial sim-data/assets

sha256sum downloads/og_assets_1_1_0.tar.gz > logs/assets_archive.sha256
echo "ASSETS_DOWNLOAD_PASS"
