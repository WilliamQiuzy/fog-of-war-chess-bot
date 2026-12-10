#!/usr/bin/env bash
# Runs on the box: second backup - everything made since the first one (21:03 UTC): the opponent networks and their
# reports, the logs (with the seat and belief results), the game records of the matches played since.  The fitting
# rows (~/fow/data/oppdata*) are left out: sprint.data.build_oppdata rebuilds them from the replays in seconds.
cd ~/fow/runs
new=$(cd arena && find . -maxdepth 1 -type d -newer ~/fow/backup-2026-11-20T21.tar.gz | sed 's#^\./##' | grep -v '^\.$' | sed 's#^#arena/#')
nice -n 10 tar -cf - logs opp-* $new 2>/dev/null | nice -n 10 pigz -p 6 -3 > ~/fow/backup-2026-11-21-b.tar.gz
ls -la ~/fow/backup-2026-11-21-b.tar.gz
echo done > ~/fow/backup2.done
