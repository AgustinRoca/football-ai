#!/usr/bin/env bash
# Downloads the five Bundesliga sample clips used by the scripts into videos/.
# Same files and sources as roboflow/sports examples/soccer/setup.sh.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p videos

download() {
  local id="$1" name="$2"
  if [ -f "videos/$name" ]; then
    echo "videos/$name already exists, skipping"
  else
    gdown -O "videos/$name" "https://drive.google.com/uc?id=$id"
  fi
}

download 12TqauVZ9tLAv8kWxTTBFWtgt2hNQ4_ZF 0bfacc_0.mp4
download 19PGw55V8aA6GZu5-Aac5_9mCy3fNxmEf 2e57b9_0.mp4
download 1OG8K6wqUw9t7lp9ms1M48DxRhwTYciK- 08fd33_0.mp4
download 1yYPKuXbHsCxqjA9G-S6aeR2Kcnos8RPU 573e61_0.mp4
download 1vVwjW1dE1drIdd4ZSILfbCGPD4weoNiu 121364_0.mp4
