"""Draws a game recorded by tools/demo_record.py: the true board, what one bot saw, and what it believed.

    python tools/demo_render.py runs/demo/game.json --hero white --out docs/demonstrations/game.gif
                                [--still docs/demonstrations/game.png --at 14] [--seconds 1.3]

One picture per decision of the chosen side ("hero"), all three boards at the same instant, the moment before
its move:

- left: the true position, with the opponent's last move marked and the hero's answer as an arrow;
- middle: the hero's view, the squares it cannot see in fog;
- right: its belief.  In the fog each square carries the enemy piece the belief thinks likeliest there, as
  solid as the belief is sure, with the share in percent; a frame marks the squares where an unseen enemy
  piece really stands, so belief and truth can be compared at a glance.

Below: the move, what the search reported, how well the belief places the unseen men, and the course of the
game so far.  Needs Pillow and python-chess; the piece images are in tools/demo_pieces (see THIRD_PARTY.md).
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import chess
from PIL import Image, ImageChops, ImageDraw, ImageFont

PIECES = Path(__file__).resolve().parent / "demo_pieces"
K = 2  # drawn at this multiple of the final size, then reduced: smooth edges
WIDTH, HEIGHT = 1280, 720
SQUARE = 48
BOARD = 8 * SQUARE
MARGIN, GAP = 38, 26
BOARD_TOP = 126
STRIP_TOP = 566

BACKGROUND = (15, 19, 26)
PANEL = (23, 29, 39)
INK, MUTED, FAINT = (236, 240, 246), (146, 157, 173), (74, 85, 102)
LIGHT, DARK = (232, 236, 241), (134, 156, 181)
FOG_LIGHT, FOG_DARK = (38, 47, 61), (31, 39, 52)
ACCENT, HEAT, TRUTH, WARN = (96, 211, 148), (255, 176, 46), (64, 201, 214), (255, 107, 107)
LAST_MOVE = (247, 214, 92)
FONTS = (
    ("/System/Library/Fonts/HelveticaNeue.ttc", "Regular", "Bold"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", None, None),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", None, None),
)
MIN_GHOST = 0.06  # a belief share below this draws nothing
MIN_LABEL = 0.20  # ... and below this no percentage
TRANSPARENT = 255  # the palette index a film keeps for "as in the picture before"
SWATCH = 96  # rows of plain arrow colours added to the pictures a film's palette is taken from
NAMES = {True: "White", False: "Black"}


@dataclass(frozen=True)
class Decision:
    """One move of the hero: the recorded frame, and the opponent's move before it (None on move one)."""

    frame: dict[str, Any]
    before: dict[str, Any] | None
    number: int  # the hero's own move count, from 1


def decisions(record: dict[str, Any], hero: chess.Color) -> list[Decision]:
    frames = record["frames"]
    found: list[Decision] = []
    for index, frame in enumerate(frames):
        if frame.get("move") is None or (frame["ply"] % 2 == 0) != hero or not frame.get("mind"):
            continue
        found.append(Decision(frame, frames[index - 1] if index else None, len(found) + 1))
    if not found:
        raise ValueError(f"the record holds no belief for {NAMES[hero]}: was it a recorded ladder bot?")
    return found


@lru_cache(maxsize=None)
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path, regular, heavy in FONTS:
        if not Path(path).exists():
            continue
        if regular is None:
            if bold == ("Bold" in path):
                return ImageFont.truetype(path, size * K)
            continue
        for index in range(16):  # a collection: find the face by its style name
            try:
                face = ImageFont.truetype(path, size * K, index=index)
            except OSError:
                break
            if face.getname()[1] == (heavy if bold else regular):
                return face
    return ImageFont.load_default(size * K)


@lru_cache(maxsize=None)
def sprite(symbol: str, size: int) -> Image.Image:
    name = ("w" if symbol.isupper() else "b") + symbol.upper()
    return Image.open(PIECES / f"{name}.png").convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)


def faded(image: Image.Image, alpha: float) -> Image.Image:
    result = image.copy()
    result.putalpha(result.getchannel("A").point(lambda value: int(value * alpha)))
    return result


def cell(square: int, hero: chess.Color) -> tuple[int, int]:
    """Top-left corner of a square inside a board picture, the hero's side at the bottom."""
    file, rank = chess.square_file(square), chess.square_rank(square)
    column, row = (file, 7 - rank) if hero else (7 - file, rank)
    return column * SQUARE * K, row * SQUARE * K


def is_light(square: int) -> bool:
    return (chess.square_file(square) + chess.square_rank(square)) % 2 == 1


def tint(image: Image.Image, square: int, hero: chess.Color, colour: tuple[int, int, int], alpha: float) -> None:
    x, y = cell(square, hero)
    side = SQUARE * K
    image.alpha_composite(Image.new("RGBA", (side, side), (*colour, int(255 * alpha))), (x, y))


def draw_piece(image: Image.Image, square: int, hero: chess.Color, symbol: str, alpha: float = 1.0) -> None:
    x, y = cell(square, hero)
    picture = sprite(symbol, SQUARE * K)
    image.alpha_composite(picture if alpha >= 1 else faded(picture, alpha), (x, y))


def draw_coordinates(image: Image.Image, hero: chess.Color) -> None:
    draw = ImageDraw.Draw(image)
    small = font(10, bold=True)
    for index in range(8):
        file_square = chess.square(index, 0 if hero else 7)
        rank_square = chess.square(0 if hero else 7, index)
        x, y = cell(file_square, hero)
        draw.text((x + SQUARE * K - 3 * K, y + SQUARE * K - 2 * K), chess.FILE_NAMES[index], font=small, anchor="rs",
                  fill=(*MUTED, 255))
        x, y = cell(rank_square, hero)
        draw.text((x + 3 * K, y + 2 * K), chess.RANK_NAMES[index], font=small, anchor="la", fill=(*MUTED, 255))


def draw_arrow(image: Image.Image, uci: str, hero: chess.Color, colour: tuple[int, int, int], alpha: float = 0.85) -> None:
    move = chess.Move.from_uci(uci)
    half = SQUARE * K / 2
    (x0, y0), (x1, y1) = cell(move.from_square, hero), cell(move.to_square, hero)
    start, end = (x0 + half, y0 + half), (x1 + half, y1 + half)
    length = math.hypot(end[0] - start[0], end[1] - start[1])
    if length == 0:
        return
    ux, uy = (end[0] - start[0]) / length, (end[1] - start[1]) / length
    head, width = 15 * K, 7 * K
    tail = (start[0] + ux * 10 * K, start[1] + uy * 10 * K)
    neck = (end[0] - ux * head, end[1] - uy * head)
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    fill = (*colour, int(255 * alpha))
    draw.line([tail, neck], fill=fill, width=width)
    draw.ellipse([tail[0] - width / 2, tail[1] - width / 2, tail[0] + width / 2, tail[1] + width / 2], fill=fill)
    draw.polygon([end, (neck[0] - uy * head * 0.62, neck[1] + ux * head * 0.62),
                  (neck[0] + uy * head * 0.62, neck[1] - ux * head * 0.62)], fill=fill)
    image.alpha_composite(layer)


def empty_board(hero: chess.Color, fogged: str | None = None) -> Image.Image:
    """The squares; with a view, those it does not show are fog."""
    image = Image.new("RGBA", (BOARD * K, BOARD * K), (*DARK, 255))
    draw = ImageDraw.Draw(image)
    for square in range(64):
        x, y = cell(square, hero)
        if fogged is not None and fogged[square] == "?":
            colour = FOG_LIGHT if is_light(square) else FOG_DARK
        else:
            colour = LIGHT if is_light(square) else DARK
        draw.rectangle([x, y, x + SQUARE * K - 1, y + SQUARE * K - 1], fill=(*colour, 255))
    return image


def true_board(frame: dict[str, Any], before: dict[str, Any] | None, hero: chess.Color, answer: str | None,
               colour: tuple[int, int, int] = ACCENT) -> Image.Image:
    image = empty_board(hero)
    if before is not None and before.get("move"):
        last = chess.Move.from_uci(before["move"])
        for square in (last.from_square, last.to_square):
            tint(image, square, hero, LAST_MOVE, 0.55)
    for square, symbol in enumerate(frame["board"]):
        if symbol != "-":
            draw_piece(image, square, hero, symbol)
    draw_coordinates(image, hero)
    if answer:
        draw_arrow(image, answer, hero, colour)
    return image


def king_capture(board: str, ply: int) -> str | None:
    """The move that takes the king in a final position, if the side to move has one."""
    position = position_of(board, ply)
    mover = position.turn
    king = position.king(not mover)
    if king is None:
        return None
    attackers = sorted(position.attackers(mover, king))
    return chess.Move(attackers[0], king).uci() if attackers else None


def seen_board(frame: dict[str, Any], hero: chess.Color, answer: str | None) -> Image.Image:
    view = frame["white" if hero else "black"]
    image = empty_board(hero, view)
    for square, symbol in enumerate(view):
        if symbol not in "?-":
            draw_piece(image, square, hero, symbol)
    draw_coordinates(image, hero)
    if answer:
        draw_arrow(image, answer, hero, ACCENT)
    return image


def believed_board(frame: dict[str, Any], hero: chess.Color, answer: str | None) -> Image.Image:
    view = frame["white" if hero else "black"]
    image = empty_board(hero, view)
    belief = dict((square, entry) for square, entry in frame["mind"]["belief"])
    labels: list[tuple[int, float]] = []
    for square in range(64):
        if view[square] != "?":
            if view[square] != "-":
                draw_piece(image, square, hero, view[square])
            continue
        entry = belief.get(square, {})
        total = min(1.0, sum(entry.values()))
        if total < MIN_GHOST:
            continue
        tint(image, square, hero, HEAT, 0.08 + 0.40 * total)
        likeliest = max(entry, key=entry.get)
        draw_piece(image, square, hero, likeliest, 0.35 + 0.65 * min(1.0, entry[likeliest] / 0.9))
        if total >= MIN_LABEL:
            labels.append((square, total))
    draw = ImageDraw.Draw(image)
    side = SQUARE * K
    enemy_lower = hero  # Black's men are lower case: the enemy of a White hero
    for square, symbol in enumerate(frame["board"]):
        if view[square] == "?" and symbol.isalpha() and symbol.islower() == enemy_lower:
            x, y = cell(square, hero)
            draw.rectangle([x + K // 2, y + K // 2, x + side - K // 2 - 1, y + side - K // 2 - 1], outline=(*TRUTH, 255), width=3 * K // 2)
    small = font(10, bold=True)
    for square, total in labels:
        x, y = cell(square, hero)
        text = f"{round(total * 100)}"
        box = draw.textbbox((0, 0), text, font=small)
        w, h = box[2] - box[0], box[3] - box[1]
        left, top = x + side - w - 5 * K, y + 3 * K
        draw.rounded_rectangle([left - 2 * K, top - K, left + w + 2 * K, top + h + 3 * K], radius=2 * K,
                               fill=(*BACKGROUND, 225))
        draw.text((left, top), text, font=small, fill=(*HEAT, 255))
    draw_coordinates(image, hero)
    if answer:
        draw_arrow(image, answer, hero, ACCENT)
    return image


def position_of(board: str, ply: int) -> chess.Board:
    position = chess.Board(None)
    for square, symbol in enumerate(board):
        if symbol != "-":
            position.set_piece_at(square, chess.Piece.from_symbol(symbol))
    position.turn = ply % 2 == 0
    return position


def move_text(board: str, ply: int, uci: str) -> str:
    """The move in chess notation, without a check mark: nobody is told of a check in this game, and a move
    that leaves the king open (which orthodox notation has no word for) is a move like any other."""
    position, move = position_of(board, ply), chess.Move.from_uci(uci)
    piece = position.piece_at(move.from_square)
    if piece is None:
        return uci
    target = chess.SQUARE_NAMES[move.to_square]
    sideways = chess.square_file(move.from_square) != chess.square_file(move.to_square)
    if piece.piece_type == chess.KING and abs(chess.square_file(move.from_square) - chess.square_file(move.to_square)) == 2:
        return "O-O" if chess.square_file(move.to_square) == 6 else "O-O-O"
    if piece.piece_type == chess.PAWN:
        text = (chess.FILE_NAMES[chess.square_file(move.from_square)] + "x" if sideways else "") + target
        return text + ("=" + chess.piece_symbol(move.promotion).upper() if move.promotion else "")
    rivals = [square for square in position.attackers(piece.color, move.to_square)
              if square != move.from_square and position.piece_at(square) == piece]
    origin = ""
    if rivals:
        if all(chess.square_file(square) != chess.square_file(move.from_square) for square in rivals):
            origin = chess.FILE_NAMES[chess.square_file(move.from_square)]
        elif all(chess.square_rank(square) != chess.square_rank(move.from_square) for square in rivals):
            origin = chess.RANK_NAMES[chess.square_rank(move.from_square)]
        else:
            origin = chess.SQUARE_NAMES[move.from_square]
    taken = "x" if position.piece_at(move.to_square) is not None else ""
    return piece.symbol().upper() + origin + taken + target


def big(count: float) -> str:
    return f"{count / 1e6:.1f}M" if count >= 1e6 else f"{count / 1e3:.0f}k" if count >= 1e3 else f"{count:.0f}"


def search_line(mind: dict[str, Any]) -> tuple[str, str | None]:
    """What the search said about this move, and a note when something other than the search picked it."""
    report = mind.get("report", {})
    parts = []
    if "depth" in report:
        parts.append(f"depth {report['depth']}")
    if "nodes" in report:
        parts.append(f"{big(report['nodes'])} positions")
    if "value" in report:
        parts.append(f"expects {report['value']:+.2f}")
    note = None
    advice = report.get("eng")
    if isinstance(report.get("prep"), dict) and report["prep"].get("move"):
        note = "played from the prepared table"
    elif report.get("setup") not in (None, "-"):
        note = "opening set-up move"
    elif isinstance(advice, dict) and advice.get("from") != advice.get("to"):
        note = f"the chess-engine adviser overruled the search's {advice['from']}"
    elif isinstance(advice, dict):
        note = "the chess-engine adviser agreed"
    return "Search: " + ", ".join(parts) if parts else "", note


def meter(draw: ImageDraw.ImageDraw, x: int, y: int, width: int, share: float, colour: tuple[int, int, int]) -> None:
    height = 8 * K
    draw.rounded_rectangle([x, y, x + width, y + height], radius=height // 2, fill=FAINT)
    if share > 0:
        draw.rounded_rectangle([x, y, x + max(height, int(width * min(1.0, share))), y + height], radius=height // 2,
                               fill=colour)


def chart(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], values: list[float | None], upto: int,
          low: float, high: float, colour: tuple[int, int, int], title: str, shown: str, zero: bool = False) -> None:
    """A line over the hero's moves so far, the present one marked; the rest of the game stays empty."""
    x0, y0, x1, y1 = box
    draw.text((x0, y0 - 18 * K), title, font=font(12, bold=True), fill=MUTED)
    draw.text((x1, y0 - 19 * K), shown, font=font(13, bold=True), fill=colour, anchor="ra")
    draw.rounded_rectangle([x0, y0, x1, y1], radius=4 * K, fill=PANEL)
    span = max(1, len(values) - 1)

    def point(index: int, value: float) -> tuple[float, float]:
        share = (min(high, max(low, value)) - low) / (high - low)
        return x0 + 6 * K + (x1 - x0 - 12 * K) * index / span, y1 - 5 * K - (y1 - y0 - 10 * K) * share
    if zero:
        middle = point(0, 0.0)[1]
        draw.line([(x0 + 4 * K, middle), (x1 - 4 * K, middle)], fill=FAINT, width=K)
    line = [point(index, value) for index, value in enumerate(values[:upto + 1]) if value is not None]
    if len(line) > 1:
        draw.line(line, fill=colour, width=2 * K, joint="curve")
    if line:
        x, y = line[-1]
        draw.ellipse([x - 4 * K, y - 4 * K, x + 4 * K, y + 4 * K], fill=colour, outline=BACKGROUND, width=K)


def headline(record: dict[str, Any], hero: chess.Color) -> str:
    other = record["black" if hero else "white"]
    return f"{record['white' if hero else 'black'].capitalize()} as {NAMES[hero]} against {'itself' if other == record['white' if hero else 'black'] else other}"


def render(record: dict[str, Any], hero: chess.Color, turns: list[Decision], index: int, finished: bool = False) -> Image.Image:
    """The picture of decision ``index``; ``finished`` shows the final position and the result instead."""
    turn = turns[index]
    frame, mind = turn.frame, turn.frame["mind"]
    last = record["frames"][-1]
    shown = {**frame, "board": last["board"], "white": last["white"], "black": last["black"]} if finished else frame
    answer = None if finished else frame["move"]
    image = Image.new("RGBA", (WIDTH * K, HEIGHT * K), (*BACKGROUND, 255))
    draw = ImageDraw.Draw(image)
    me, them = NAMES[hero], NAMES[not hero]

    draw.text((MARGIN * K, 24 * K), "Fog-of-War chess", font=font(24, bold=True), fill=INK)
    draw.text((MARGIN * K, 58 * K), headline(record, hero) + f", {record['timeControl']['baseSeconds']:g} s + "
              f"{record['timeControl']['incrementSeconds']:g} s a move", font=font(14), fill=MUTED)
    status = f"{record['result']}  ·  {record['reason']}" if finished else f"{me}'s move {turn.number} of {len(turns)}"
    draw.text(((WIDTH - MARGIN) * K, 30 * K), status, font=font(17, bold=True), fill=ACCENT if finished else INK, anchor="ra")

    lefts = [MARGIN + n * (BOARD + GAP) for n in range(3)]
    titles = ("THE TRUE POSITION", f"WHAT {me.upper()} SEES",
              f"WHAT {me.upper()} BELIEVED AT ITS LAST MOVE" if finished else f"WHAT {me.upper()} BELIEVES")
    capture = king_capture(last["board"], last["ply"]) if finished and record["reason"] == "King capturable" else None
    boards = (true_board(shown, None, hero, capture, WARN) if finished else true_board(frame, turn.before, hero, answer),
              seen_board(shown, hero, answer), believed_board(frame, hero, answer))
    for left, title, board in zip(lefts, titles, boards):
        draw.text((left * K, (BOARD_TOP - 25) * K), title, font=font(13, bold=True), fill=MUTED)
        draw.rounded_rectangle([left * K - 3 * K, BOARD_TOP * K - 3 * K, (left + BOARD) * K + 3 * K - 1,
                                (BOARD_TOP + BOARD) * K + 3 * K - 1], radius=5 * K, fill=PANEL)
        image.alpha_composite(board, (left * K, BOARD_TOP * K))
    legend_y = (BOARD_TOP + BOARD + 12) * K
    first = f"yellow: {them}'s last move   arrow: {me}'s answer"
    if finished:
        first = "red arrow: the king can be taken" if capture else "the final position"
    draw.text((lefts[0] * K, legend_y), first, font=font(13), fill=MUTED)
    draw.text((lefts[1] * K, legend_y), "dark squares are out of sight", font=font(13), fill=MUTED)
    draw.text((lefts[2] * K, legend_y), "ghost: likeliest piece, belief in %", font=font(13), fill=MUTED)
    draw.text(((lefts[2] + BOARD) * K, legend_y), "really there", font=font(13), fill=MUTED, anchor="ra")
    mark = (lefts[2] + BOARD) * K - int(draw.textlength("really there", font=font(13))) - 20 * K
    draw.rectangle([mark, legend_y + 3 * K, mark + 11 * K, legend_y + 14 * K], outline=TRUTH, width=2 * K)

    top = STRIP_TOP * K
    if finished:
        winner = {"1-0": "White wins", "0-1": "Black wins"}.get(record["result"], "Drawn")
        draw.text((MARGIN * K, top), f"AFTER {last['ply']} HALF-MOVES", font=font(12, bold=True), fill=MUTED)
        draw.text((MARGIN * K, top + 20 * K), winner, font=font(30, bold=True), fill=ACCENT)
        if record["reason"] == "King capturable":
            draw.text((MARGIN * K, top + 66 * K), f"{NAMES[last['ply'] % 2 == 1]} left its king open to capture.", font=font(15), fill=INK)
            draw.text((MARGIN * K, top + 90 * K), "Nobody is told of a check in this game.", font=font(14), fill=MUTED)
        else:
            draw.text((MARGIN * K, top + 66 * K), record["reason"], font=font(15), fill=INK)
    else:
        told = "THE FIRST MOVE OF THE GAME"
        if turn.before:
            told = f"{them.upper()} JUST PLAYED {move_text(turn.before['board'], turn.before['ply'], turn.before['move'])}"
        draw.text((MARGIN * K, top), told, font=font(12, bold=True), fill=MUTED)
        draw.text((MARGIN * K, top + 20 * K), f"{me} plays {move_text(frame['board'], frame['ply'], frame['move'])}",
                  font=font(30, bold=True), fill=INK)
        line, note = search_line(mind)
        draw.text((MARGIN * K, top + 66 * K), line, font=font(15), fill=INK)
        if note:
            draw.text((MARGIN * K, top + 91 * K), note[0].upper() + note[1:], font=font(14), fill=HEAT)

    middle = (MARGIN + BOARD + GAP) * K
    located = mind.get("located")
    when = " AT ITS LAST MOVE" if finished else ""  # the belief is not asked again after the game
    draw.text((middle, top), "UNSEEN ENEMY MEN PLACED RIGHT" + when, font=font(12, bold=True), fill=MUTED)
    draw.text((middle, top + 18 * K), "all in sight" if located is None else f"{round(located * 100)}%", font=font(26, bold=True),
              fill=TRUTH)
    draw.text((middle + BOARD * K, top + 30 * K), f"{mind.get('hidden', 0)} out of sight", font=font(13), fill=MUTED, anchor="ra")
    meter(draw, middle, top + 56 * K, BOARD * K, 1.0 if located is None else located, TRUTH)
    particles = mind.get("particles", 0)
    draw.text((middle, top + 78 * K), "POSITIONS HELD POSSIBLE" + when, font=font(12, bold=True), fill=MUTED)
    draw.text((middle + BOARD * K, top + 76 * K), f"{particles:,}", font=font(14, bold=True), fill=INK, anchor="ra")
    meter(draw, middle, top + 98 * K, BOARD * K, math.log10(max(1, particles)) / math.log10(40000), HEAT)
    truth = mind.get("truth", 0.0)
    share = "under 0.1%" if 0 < truth < 0.001 else f"{truth:.1%}"
    held = f"the true one is among them ({share} of the weight)" if truth > 0 else "the true one is not among them"
    draw.text((middle, top + 114 * K), held, font=font(13), fill=MUTED if truth > 0 else WARN)

    right = (MARGIN + 2 * (BOARD + GAP)) * K
    values = [entry.frame["mind"].get("report", {}).get("value") for entry in turns]
    placed = [entry.frame["mind"].get("located") for entry in turns]
    value = values[index]
    chart(draw, (right, top + 18 * K, right + BOARD * K, top + 60 * K), values, index, -1.0, 1.0, ACCENT,
          f"{me.upper()}'S OWN EXPECTATION", "" if value is None else f"{value:+.2f}", zero=True)
    chart(draw, (right, top + 92 * K, right + BOARD * K, top + 134 * K), placed, index, 0.0, 1.0, TRUTH,
          "UNSEEN MEN PLACED RIGHT", "" if located is None else f"{round(located * 100)}%")
    return image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS).convert("RGB")


def quantized(pictures: list[Image.Image]) -> list[Image.Image]:
    """The pictures on one palette for the whole film, so that still parts do not flicker."""
    step = max(1, len(pictures) // 8)
    sample = [*pictures[:-1:step][:8], pictures[-1]]  # the last picture has colours of its own (the result)
    marks = [tuple(round(0.85 * mark + 0.15 * base) for mark, base in zip(colour, square))
             for colour in (WARN, ACCENT) for square in (LIGHT, DARK)]  # the arrows: small, and they must stay true
    block = pictures[0].width // len(marks)
    sheet = Image.new("RGB", (pictures[0].width, pictures[0].height * len(sample) + SWATCH))
    for row, picture in enumerate(sample):
        sheet.paste(picture, (0, picture.height * row))
    for column, colour in enumerate(marks):
        sheet.paste(colour, (column * block, sheet.height - SWATCH, (column + 1) * block, sheet.height))
    palette = sheet.quantize(colors=TRANSPARENT, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    return [picture.quantize(palette=palette, dither=Image.Dither.NONE) for picture in pictures]


def film_frames(pictures: list[Image.Image]) -> list[Image.Image]:
    """Palette pictures for a GIF; from the second on, every pixel that did not change is left transparent
    (a much smaller file)."""
    whole = quantized(pictures)
    frames = [whole[0]]
    for before, now in zip(whole, whole[1:]):
        changed = ImageChops.difference(Image.frombytes("L", now.size, now.tobytes()),
                                        Image.frombytes("L", before.size, before.tobytes()))
        same = changed.point(lambda value: 255 if value == 0 else 0)
        frame = now.copy()
        frame.paste(TRANSPARENT, mask=same)
        frames.append(frame)
    return frames


def save_gif(pictures: list[Image.Image], durations: list[int], path: Path) -> None:
    frames = film_frames(pictures)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=False,
                   disposal=1, transparency=TRANSPARENT)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("record", type=Path, help="a record of tools/demo_record.py")
    parser.add_argument("--hero", choices=("white", "black"), default="white", help="whose view and belief to show")
    parser.add_argument("--out", type=Path, default=None, help="the film (GIF)")
    parser.add_argument("--still", type=Path, default=None, help="one picture (PNG), of the move given by --at")
    parser.add_argument("--at", type=int, default=None, help="the hero's move number for --still (default: mid-game)")
    parser.add_argument("--seconds", type=float, default=1.3, help="how long each move is shown")
    parser.add_argument("--first", type=int, default=1, help="start the film at this move of the hero")
    args = parser.parse_args(argv)
    if args.out is None and args.still is None:
        parser.error("nothing to do: give --out, --still or both")
    record = json.loads(args.record.read_text())
    hero = args.hero == "white"
    turns = decisions(record, hero)
    if args.still is not None:
        number = args.at if args.at is not None else (len(turns) + 1) // 2
        if not 1 <= number <= len(turns):
            parser.error(f"--at must be between 1 and {len(turns)}")
        args.still.parent.mkdir(parents=True, exist_ok=True)
        render(record, hero, turns, number - 1).save(args.still, optimize=True)
        print(f"move {number} -> {args.still}")
    if args.out is not None:
        if not 1 <= args.first <= len(turns):
            parser.error(f"--first must be between 1 and {len(turns)}")
        chosen = range(args.first - 1, len(turns))
        pictures = [render(record, hero, turns, index) for index in chosen]
        pictures.append(render(record, hero, turns, len(turns) - 1, finished=True))
        durations = [int(args.seconds * 1000)] * (len(pictures) - 1) + [int(args.seconds * 4000)]
        save_gif(pictures, durations, args.out)
        print(f"{len(pictures)} pictures -> {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
