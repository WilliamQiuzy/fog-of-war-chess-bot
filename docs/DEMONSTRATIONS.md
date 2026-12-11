# Demonstrations: Belief and Decision Traces from Two Recorded Games

This document presents two recorded games of the ladder version (v16) playing against itself, each shown
from the perspective of one side. The animations, the still images and the game records from which they
were rendered are located in `docs/demonstrations/`.

| Animation | Perspective | Game |
|---|---|---|
| [`white.gif`](demonstrations/white.gif) | White | 68 half-moves, won by White (seed 37) |
| [`black.gif`](demonstrations/black.gif) | Black | 42 half-moves, won by White; the animation follows the losing side (seed 23) |

![The bot as White](demonstrations/white.gif)

**Figure 1.** `white.gif`: the game of seed 37 from White's perspective.

![The bot as Black](demonstrations/black.gif)

**Figure 2.** `black.gif`: the game of seed 23 from Black's perspective.

## 1. Reading a Frame

Each frame shows one decision of the side the animation follows. All three boards depict the same instant,
immediately before that side's move, and that side is placed at the bottom of each board.

- **True position** (left). The position held by the referee, which neither player observes in full. The
  opponent's last move is highlighted in yellow; the green arrow indicates the move the bot is about to
  play.
- **Observation** (centre). The bot's own men and every square to which one of them could move; all other
  squares are fog. This observation, the clock and the bot's own earlier moves constitute the entire input
  available to the bot.
- **Belief** (right). The bot maintains up to 40,000 weighted candidates for the true position. On each
  fogged square, the enemy piece that the candidates most frequently place there is drawn with an opacity
  that increases with its share of the weight; the number is the share, in percent, of the weight in which
  *any* enemy piece occupies the square. A turquoise outline marks the squares on which an unseen enemy
  piece actually stands. An outlined square with an opaque piece is a piece the bot has located; an
  outlined square without a piece is a piece it has lost track of; a translucent piece without an outline
  is a piece it suspects where none stands.

The area below the boards reports:

- the move and the search statistics for it: depth, number of positions visited, and the expected value on
  a scale from −1 (lost) to +1 (won). A line in orange indicates that the move did not originate from the
  search alone: it came from the opening set-up or the prepared table, or the engine adviser confirmed or
  overruled the search;
- **unseen enemy men placed right**: the mean weight, over the enemy men out of sight, that the belief
  assigns to the correct piece on the correct square;
- **positions held possible**: the number of candidates, and whether the true position is among them;
- two curves over the course of the game: the bot's own expected value, and the accuracy with which it
  places the unseen men.

The final frame shows the terminal position. A red arrow denotes the king capture that ended the game:
under the rules of this variant no check is announced, and a side that leaves its king open to capture has
lost.

## 2. Observations

**`white.gif`: a win with a partly incorrect belief.** White's first move is taken from the prepared
table; thereafter the search decides, with the adviser confirming or overruling it. Over the game White
assigns the unseen black men a mean weight of 0.89 on their true squares (never below 0.69), and the true
position is among its candidates at all 34 of its moves. The belief is nevertheless wrong in details that
matter to a chess player. At move 28 (`Nxe6`, also the still image `white.png`) the belief places Black's
queen on d7 with 85%; the queen actually stands on e8, an outlined square without a piece, to which the
belief assigns 3%. The move is sound for either square, which illustrates the sense in which the bot plays
positions it knows only in part.

**`black.gif`: a loss to a piece believed to be elsewhere.** The same bot is seen from the other side of a
shorter game. Through 18 moves Black's expected value remains close to level. At move 19 White has just
recaptured on e4, a square Black cannot see. Black's belief takes the capturing piece to be a bishop (78%)
or a rook (21%) and keeps White's queen on its initial square d1 (87%); it was in fact the queen (2% in the
belief). One move later the queen stands on h7 in plain sight, and the expected value falls from −0.07 to
−1.00. Black's final move leaves its king where the queen can capture it, the queen standing on a square
that Black does not see and to which its belief assigns 69%.

Because both games are self-play, one of the two animations necessarily follows the losing side; it is
also the more instructive of the two. It illustrates the first finding of the experimental record: games
in this variant are lost to men the mover does not see.

## 3. Production

```sh
python tools/fetch_deps.py starter && bash sprint/search/build.sh
python tools/demo_record.py --out runs/demo/game.json --seed 37 --engine "$(command -v stockfish)"
python tools/demo_render.py runs/demo/game.json --hero white --out docs/demonstrations/white.gif
```

`tools/demo_record.py` plays the game in a single process under the referee's rules from the course
starter kit. Before every half-move both sides receive their observation; the side to move answers on its
own clock (180 s and 2 s per move, as on the ladder), and the bot does not compute while the other side is
to move. Both sides are the ladder bot as configured by `tools/package_v16.sh`, with the models and the
prepared table of `models/v16` and different random seeds. After a side has answered, the recorder reads
its belief from the search library together with its own log line. The true board is never passed to a
bot; the outlines on the belief board are drawn afterwards from the referee's position.

`tools/demo_render.py` requires only Pillow and python-chess. The option `--still PICTURE.png --at N`
writes a single decision, and `--hero black` follows the other side.

## 4. Differences from Ladder Conditions and Selection of Games

- The games were played on a laptop, not on the two cores of the arena.
- The adviser was the Stockfish build installed on that laptop (version 19), not the Stockfish 16 that the
  ladder package compiles. It is queried in the same manner (5,000 nodes on samples of the belief).
- Five self-play games were recorded with different seeds: three wins for White (two of them the same game
  move for move, seeds 23 and 59) and two draws by repetition. The two games shown are the two distinct
  decisive games. White won both, so no animation of a win as Black exists. Two further games against the
  observation network playing without search were recorded and are not shown; the ladder bot won one and
  lost the other. The records of the two games shown are in `docs/demonstrations/`, so that the animations
  can be rendered again and every other decision inspected.
- A mirror game carries no information about strength against other bots; Section 5.6 of
  [EXPERIMENTS.md](EXPERIMENTS.md) explains why such games overestimated the bot.
