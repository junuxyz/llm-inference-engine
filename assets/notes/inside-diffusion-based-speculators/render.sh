#!/bin/sh
# usage: ./render.sh name width height   (renders name.py -> name.svg -> name.png at 2x)
set -e
cd "$(dirname "$0")"
python3 "$1.py" "$1.svg"
printf '<html><body style="margin:0">%s</body></html>' "$(cat "$1.svg")" > "/tmp/$1.html"
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --hide-scrollbars \
  --force-device-scale-factor=2 --window-size="$2,$3" --screenshot="$PWD/$1.png" "file:///tmp/$1.html" 2>/dev/null
xattr -d com.apple.quarantine "$1.png" 2>/dev/null || true
