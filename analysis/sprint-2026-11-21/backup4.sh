#!/usr/bin/env bash
# Runs on the box: fourth backup - what was made after 02:45 UTC on 2026-11-21: the logs (with the seat, belief
# and threat results), the two policy networks fitted to the top teams (best checkpoint only), the two strong-team
# evaluations, the value networks, the opponent networks with and without memory, and the games of the ten matches
# played since.  The fitting rows (~/fow/data/oppdata-mem) are left out: build_oppdata --memory rebuilds them.
cd ~/fow/runs
arena=""
for name in x03-b x06-b x03u0-b ec1850-b ec1950-b ptop-b prating-b rd05-b av6-b rd05av6-b; do arena="$arena arena/$name"; done
nets=$(ls -d box-v5-*-128x10/ckpt-best.pt box-v5-*-128x10/*.json 2>/dev/null)
nice -n 10 tar -cf - logs opp-m0 opp-m1 val-* eval-c1850 eval-c1950 $nets $arena 2>/dev/null | nice -n 10 pigz -p 8 -3 > ~/fow/backup-2026-11-21-d.tar.gz
ls -la ~/fow/backup-2026-11-21-d.tar.gz
echo done > ~/fow/backup4.done
