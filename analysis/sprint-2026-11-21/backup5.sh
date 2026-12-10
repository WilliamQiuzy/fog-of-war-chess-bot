#!/usr/bin/env bash
# Runs on the box: fifth backup - what was made after 06:10 UTC on 2026-11-21: the logs (with the queue scripts,
# the threat, exposure and blind-check results) and the games of the fifteen matches of waves 26-29
# (c10 = aversion 6 + thresholded repetition, c11 = the repetition alone, c12-c15 = the `blind` root term).
cd ~/fow/runs
arena=""
for name in c10-live-b v9-live-b2 c10-net-b v9-net-b2 c10-b c11-live-b c11-net-b c11-b c12-b c12-live-b c13-b c13-b2 c14-b c15-b c15-live-b; do arena="$arena arena/$name"; done
nice -n 10 tar -cf - logs $arena 2>/dev/null | nice -n 10 pigz -p 8 -3 > ~/fow/backup-2026-11-21-e.tar.gz
ls -la ~/fow/backup-2026-11-21-e.tar.gz
echo done > ~/fow/backup5.done
