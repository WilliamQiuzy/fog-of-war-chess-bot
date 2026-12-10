"""A scripted side for the starter protocol: plays MOVE... in order, sleeping DELAY seconds before the first.

    python scripted.py DELAY MOVE...        (then, out of moves, stops answering: the referee ends the game)
"""
import sys
import time

delay, moves = float(sys.argv[1]), sys.argv[2:]
sys.stdin.readline()
sys.stdin.readline()
print("ready", flush=True)
played = 0
for raw in sys.stdin:
    line = raw.strip()
    if len(line) == 64:
        continue
    if played == 0:
        time.sleep(delay)
    if played >= len(moves):
        break
    print("move " + moves[played], flush=True)
    played += 1
