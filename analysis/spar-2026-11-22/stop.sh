#!/bin/bash
# Stops a run started in the background together with everything it started: pool workers outlive a parent
# that is killed by itself and go on taking jobs.
#   stop.sh PATTERN      (PATTERN as for pgrep -f; matched against the parent's command line)
for parent in $(pgrep -f "$1"); do
  [ "$parent" = "$$" ] && continue
  tree="$parent"
  frontier="$parent"
  while [ -n "$frontier" ]; do
    next=""
    for p in $frontier; do next="$next $(pgrep -P "$p" | tr '\n' ' ')"; done
    frontier="$(echo $next)"
    tree="$tree $frontier"
  done
  kill $tree 2>/dev/null
  echo "stopped $tree"
done
