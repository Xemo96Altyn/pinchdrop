#!/bin/sh
cd "$(dirname "$0")"
for py in python3.13 python3.12 python3; do
  if command -v "$py" >/dev/null 2>&1; then
    exec "$py" tools/start_library.py "$@"
  fi
done
echo "Python 3.12 or 3.13 is required." >&2
exit 1
