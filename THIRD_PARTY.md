# Third-party material

This repository's own code and model files are under the MIT licence (`LICENSE`). It uses the following
material by others. Only the chess piece images of the last row are committed here.

| What | Licence | How it is used |
|---|---|---|
| Course starter kit of MIT 6.7980 (`referee.py`, `uniform_random.py`, baseline bots) | No licence stated for the Python files; piece images GPL-2.0-or-later (Cburnett, via lichess), icons ISC (Lucide) | The referee is the oracle for the rules in tests and local matches, and two of its files travel inside a packaged bot. Fetched by `tools/fetch_deps.py starter` into `starter/`, which git ignores. |
| [Stockfish 16](https://github.com/official-stockfish/Stockfish/tree/sf_16) and its network `nn-5af11540bbfe.nnue` | GPL-3.0 | Run as a separate process (UCI) to advise the search on samples of the belief. Fetched by `tools/fetch_deps.py stockfish`; its sources and licence file are copied into a packaged bot and compiled on the arena host. |
| [python-chess](https://github.com/niklasf/python-chess) 1.11.2 | GPL-3.0-or-later | Imported by the Python code (board representation, move generation). Installed from PyPI. |
| [PyTorch](https://pytorch.org), [NumPy](https://numpy.org) | BSD-3-Clause | Networks and arrays. Installed from PyPI. |
| [Misty](https://github.com/brianhliou/misty) | GPL-3.0 | Optional sparring opponent. Only an adapter (`sprint/opponents/misty_bot.py`) is here; Misty itself must be installed separately. |
| Chess piece images by Colin M.L. Burnett ("Cburnett"), in the form python-chess ships them | Offered by their author under the GFDL, the BSD licence and the GPL; used here under the BSD licence | Rendered to the twelve PNG files in `tools/demo_pieces/`, which `tools/demo_render.py` draws the demo pictures in `docs/demo/` with. |

Notes

- A packaged bot (the ZIP that `sprint/box/package_bot.py` writes) contains Stockfish's sources with its
  licence and two files of the starter kit. Distributing such a ZIP means distributing those works under
  their own terms; this repository does not distribute one.
- Because the Python code imports python-chess, a combined work that includes python-chess falls under
  the GPL-3.0; the MIT licence of this code is compatible with that.
- Game records used for fitting and analysis came from the course arena's public API. They are not
  redistributed here, apart from two small test fixtures in `sprint/tests/fixtures/`.
