#!/bin/sh
# QNAP render node is 0600 root (Peach lesson): grant group rw, drop to 1000.
set -e
mkdir -p /data/hf /data/results
if [ -e /dev/dri/renderD128 ]; then
  chgrp 1000 /dev/dri/renderD128 2>/dev/null || true
  chmod 660 /dev/dri/renderD128 2>/dev/null || true
  ls -l /dev/dri/ || true
fi
chown -R 1000:1000 /data 2>/dev/null || true
echo "=== clinfo (GPU probe) ==="
clinfo -l 2>&1 | head -20 || true
exec setpriv --reuid=1000 --regid=1000 --clear-groups -- "$@"
