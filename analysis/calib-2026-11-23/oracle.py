"""Full-information search with the tuned evaluation (the private library copy in libs/s5; see native/oracle.cpp).
    FOW_SEARCH_LIBRARY=~/fow-sprint/libs/s5/libfowsearch.dylib must be set before sprint.search.pywrap loads.
One-off analysis code, not repository code."""
import ctypes
from pathlib import Path

ROOT = Path.home() / "fow-sprint"


def tuned_search(version=4):
    """search(fen, depth) -> centipawns for the side to move, by eval-v{version} (None: the hand-written one)."""
    from sprint.search import pywrap
    lib = pywrap.load_library()
    lib.foworacle_search.restype = ctypes.c_int
    lib.foworacle_search.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                     ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_longlong)]
    weights = [] if version is None else list(pywrap.read_eval_weights(ROOT / f"runs/eval-v{version}/eval.json"))
    flat = (ctypes.c_int * max(1, len(weights)))(*weights)

    def search(fen, depth):
        score, nodes = ctypes.c_int(), ctypes.c_longlong()
        if lib.foworacle_search(fen.encode(), depth, 16, 2, 1, flat, len(weights), ctypes.byref(score), ctypes.byref(nodes)) < 0:
            raise pywrap.SearchError(f"foworacle_search: bad FEN ({fen!r})")
        return score.value

    return search
