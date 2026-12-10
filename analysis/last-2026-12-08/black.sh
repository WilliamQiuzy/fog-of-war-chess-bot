#!/bin/bash
# The unpacked package as the arena runs it, its log lines kept: black.sh RUN_DIR LOG
export PATH="$HOME/fow-sprint/.venv/bin:$PATH" FOW_SEARCH_LIBRARY="$HOME/fow-sprint/libs/s6/libfowsearch.dylib"
exec /bin/bash "$1/run.sh" 2>>"$2"
