#!/bin/bash
# The scripts address files relative to the parent of this repository: this repository is <parent>/main and the
# pilot-stage files it imports are <parent>/pilot. Run once after cloning: bash setup_layout.sh
set -e
here="$(cd "$(dirname "$0")" && pwd)"
parent="$(dirname "$here")"
if [ "$(basename "$here")" != "main" ]; then
  echo "Clone this repository into a folder named 'main' (git clone <url> main), then run this script again." >&2
  exit 1
fi
if [ ! -e "$parent/pilot" ]; then ln -s "$here/pilot" "$parent/pilot"; fi
echo "layout ready: $parent/main and $parent/pilot"
