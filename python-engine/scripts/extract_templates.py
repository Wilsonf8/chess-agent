"""Extract chess piece template images from a Chess.com game screenshot.

Uses BoardDetector to find and normalize the board, then crops individual
squares based on known piece positions. Output: one 100x100 PNG per
piece+square-color combination, plus empty square templates.

Usage:
    python scripts/extract_templates.py [--image PATH] [--output DIR]

Defaults:
    --image  tests/test-images/test-image-1.png
    --output templates/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from services.board_detector import BoardDetector


def square_color(row: int, col: int) -> str:
    """Return 'light' or 'dark' for a board grid position.

    row=0 is rank 8, col=0 is file a. Chess.com convention: a1 is dark.
    """
    file_num = col + 1  # a=1 .. h=8
    rank_num = 8 - row   # row0=rank8 .. row7=rank1
    return "light" if (file_num + rank_num) % 2 == 1 else "dark"


# ---------------------------------------------------------------------------
# Board position after 1. e4 c5 2. f4 g6 (test-image-1.png)
# Grid coords: (row, col) where row=0 is rank 8, col=0 is file a
# ---------------------------------------------------------------------------
PIECE_MAP: dict[tuple[int, int], str] = {
    # Rank 8 — black pieces
    (0, 0): "bR", (0, 1): "bN", (0, 2): "bB", (0, 3): "bQ",
    (0, 4): "bK", (0, 5): "bB", (0, 6): "bN", (0, 7): "bR",
    # Rank 7 — black pawns (c7 and g7 are empty)
    (1, 0): "bP", (1, 1): "bP", (1, 3): "bP",
    (1, 4): "bP", (1, 5): "bP", (1, 7): "bP",
    # Rank 6 — g6 black pawn
    (2, 6): "bP",
    # Rank 5 — c5 black pawn
    (3, 2): "bP",
    # Rank 4 — e4/f4 white pawns
    (4, 4): "wP", (4, 5): "wP",
    # Rank 2 — white pawns (e2 and f2 are empty)
    (6, 0): "wP", (6, 1): "wP", (6, 2): "wP", (6, 3): "wP",
    (6, 6): "wP", (6, 7): "wP",
    # Rank 1 — white pieces
    (7, 0): "wR", (7, 1): "wN", (7, 2): "wB", (7, 3): "wQ",
    (7, 4): "wK", (7, 5): "wB", (7, 6): "wN", (7, 7): "wR",
}


def pick_best_square(
    piece: str, bg: str, candidates: list[tuple[int, int]]
) -> tuple[int, int]:
    """From candidates with same piece+bg, prefer back-rank (cleaner images)."""
    # Prefer rank 1 (row 7) for white, rank 8 (row 0) for black
    preferred_row = 7 if piece.startswith("w") else 0
    for r, c in candidates:
        if r == preferred_row:
            return (r, c)
    return candidates[0]


def build_extraction_plan() -> dict[str, tuple[int, int]]:
    """Build filename → (row, col) mapping, one per unique piece+bg combo."""
    # Group candidates by (piece, bg)
    groups: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for (row, col), piece in PIECE_MAP.items():
        bg = square_color(row, col)
        key = (piece, bg)
        groups.setdefault(key, []).append((row, col))

    plan: dict[str, tuple[int, int]] = {}
    for (piece, bg), candidates in groups.items():
        filename = f"{piece}_{bg}"
        plan[filename] = pick_best_square(piece, bg, candidates)

    # Empty squares — pick from rank 3 (row 5), which is fully empty
    plan["empty_dark"] = (5, 0)   # a3
    plan["empty_light"] = (5, 1)  # b3

    return plan


def extract_templates(image_path: str, output_dir: str) -> None:
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        print(f"ERROR: Cannot read image: {image_path}")
        sys.exit(1)

    # Detect and normalize board to 800x800
    detector = BoardDetector()
    result = detector.detect(image)

    if not result.board_detected:
        print("ERROR: No board detected in image")
        sys.exit(1)

    board = result.normalized_board
    cell = 800 // 8  # 100px

    print(f"Board detected (confidence={result.confidence:.3f})")

    plan = build_extraction_plan()

    for filename, (row, col) in sorted(plan.items()):
        y1, y2 = row * cell, (row + 1) * cell
        x1, x2 = col * cell, (col + 1) * cell
        crop = board[y1:y2, x1:x2]

        out_path = output_dir / f"{filename}.png"
        cv2.imwrite(str(out_path), crop)
        bg = square_color(row, col)
        print(f"  {filename}.png  ← row={row} col={col} ({bg})")

    print(f"\nSaved {len(plan)} templates to {output_dir}/")

    # Report missing templates
    all_pieces = ["wP", "wR", "wN", "wB", "wQ", "wK",
                  "bP", "bR", "bN", "bB", "bQ", "bK"]
    missing = []
    for piece in all_pieces:
        for bg in ("light", "dark"):
            name = f"{piece}_{bg}"
            if name not in plan:
                missing.append(name)
    if missing:
        print(f"\nMissing templates ({len(missing)}): {', '.join(missing)}")
        print("These require additional screenshots with pieces on non-standard squares.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract chess piece templates")
    parser.add_argument(
        "--image",
        default="tests/test-images/test-image-1.png",
        help="Path to chess game screenshot",
    )
    parser.add_argument(
        "--output",
        default="templates",
        help="Output directory for template PNGs",
    )
    args = parser.parse_args()
    extract_templates(args.image, args.output)
