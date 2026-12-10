# Demos: watching the bot think

Two recorded games of the ladder bot (version 16) against itself, each shown from one side. The films are
in `docs/demo/`, with the records they were drawn from.

| Film | Shown from | Game |
|---|---|---|
| [`white.gif`](demo/white.gif) | White | 68 half-moves, White wins (seed 37) |
| [`black.gif`](demo/black.gif) | Black | 42 half-moves, White wins: the film follows the side that loses (seed 23) |

![The bot as White](demo/white.gif)

![The bot as Black](demo/black.gif)

## How to read a picture

Every picture is one decision of the side the film follows, all three boards at the same instant: the
moment before its move. That side sits at the bottom of each board.

- **The true position** (left). What the referee holds and neither player sees in full. The opponent's last
  move is marked in yellow; the green arrow is the move the bot is about to make.
- **What the bot sees** (middle). Its observation: its own men and every square one of them could move to.
  The rest is fog. This, the clock and its own earlier moves are all the bot is given.
- **What the bot believes** (right). The bot keeps up to 40,000 weighted candidates for the true position.
  In the fog, each square shows the enemy piece that the candidates most often put there, drawn as solid as
  that share of the weight; the number is the share, in percent, of the weight in which *some* enemy piece
  stands on the square. A turquoise frame marks the squares where an unseen enemy piece really stands. A
  framed square with a solid piece is a piece the bot has placed; a framed square with nothing on it is a
  piece it has lost track of; a ghost without a frame is a piece it suspects where none is.

Under the boards:

- the move, and what the search reported for it: depth, positions visited, and the value it expects on a
  scale from −1 (lost) to +1 (won). A line in orange says when the move did not come from the search alone:
  the opening set-up, the prepared table, or the chess-engine adviser agreeing with or overruling the search;
- **unseen enemy men placed right**: over the enemy men out of sight, the mean weight the belief gives to the
  right piece on the right square;
- **positions held possible**: the number of candidates, and whether the true position is one of them;
- two curves over the game so far: the bot's own expectation, and how well it places the unseen men.

The last picture shows the final position. A red arrow is the capture of the king that ended the game: in
this game nobody is told of a check, and a side that leaves its king open to capture has lost.

## What the films show

**`white.gif`: winning with a belief that is partly wrong.** White's first move comes from the prepared
table; from then on the search decides, with the adviser agreeing or overruling it. Over the game White gives
the unseen black men a mean weight of 0.89 on their true squares (never under 0.69), and the true position is
among its candidates at all 34 of its moves. It is still wrong in the details that matter to a chess player.
At move 28 (`Nxe6`, also the still `white.png`) the belief has Black's queen on d7 at 85%; the queen stands on
e8, a framed square with nothing on it, which the belief gives 3%. The move works on either square, and that
is the sense in which the bot plays positions it only partly knows.

**`black.gif`: losing to a piece that was believed to be elsewhere.** The same bot from the other side of a
shorter game. Through 18 moves Black's expectation stays close to level. At move 19 White has just recaptured
on e4, a square Black cannot see. Black's belief says the capturing piece is a bishop (78%) or a rook (21%)
and keeps White's queen at home on d1 (87%); it was the queen (2% in the belief). One move later the queen is
on h7 in plain sight and the expectation falls from −0.07 to −1.00. Black's last move leaves its king
where the queen can take it, with the queen on a square Black does not see and believes in at 69%.

Both games are the bot against itself, so one of the two films had to follow the loser; it is the more
instructive one. The research log's first finding, that games here are lost to men the mover does not see, is
this film.

## How they were made

```sh
python tools/fetch_deps.py starter && bash sprint/search/build.sh
python tools/demo_record.py --out runs/demo/game.json --seed 37 --engine "$(command -v stockfish)"
python tools/demo_render.py runs/demo/game.json --hero white --out docs/demo/white.gif
```

`tools/demo_record.py` plays the game in one process with the referee's rules from the course starter kit:
before every half-move both sides are shown their view, the side to move answers on its own clock (180 s and
2 s a move, as on the ladder), and the bot does not think while the other side does. Both sides are the
ladder bot as `tools/package_v16.sh` configures it, with the models and the prepared table of `models/v16`
and different random seeds. After a side has answered, the recorder reads its belief out of the search
library and its own log line; the true board is never passed to a bot, and the frames on the belief board
are drawn afterwards from the referee's position.

`tools/demo_render.py` needs only Pillow and python-chess. `--still PICTURE.png --at N` writes a single
decision; `--hero black` follows the other side.

What differs from a ladder game, and what was chosen:

- The games were played on a laptop, not on the arena's two cores.
- The adviser was the Stockfish build installed on that laptop (version 19), not the Stockfish 16 the ladder
  package compiles. It is asked the same way (5,000 nodes on samples of the belief).
- Five games of the bot against itself were recorded with different seeds: three wins for White (two of
  them the same game move for move, seeds 23 and 59) and two draws by repetition. The two shown are the two
  distinct decisive games; White won both, so no film of a win as Black exists. Two further games against the
  observation network playing without search were recorded and are not shown; the ladder bot won one and
  lost the other. The records of both are in `docs/demo/`, so the films can be drawn again and every other
  decision looked at.
- A mirror game says nothing about strength against other bots; `docs/RESEARCH_LOG.md` section 5.6 explains
  why such games flattered the bot.
