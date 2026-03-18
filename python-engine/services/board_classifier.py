from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import numpy as np

from services.square_extractor import SquareExtractor
from services.piece_classifier import PieceClassifier


@dataclass
class BoardClassificationResult:
    board_matrix: List[List[Optional[str]]]
    confidence_matrix: List[List[float]]
    template_matrix: List[List[str]]
    debug: Dict[str, Any]


class BoardClassifier:
    def __init__(self, template_dir: str, board_size: int = 800) -> None:
        self.square_extractor = SquareExtractor(board_size=board_size)
        self.piece_classifier = PieceClassifier(
            template_dir=template_dir,
            template_size=board_size // 8,
        )

    def classify_board(self, normalized_board: np.ndarray) -> BoardClassificationResult:
        squares = self.square_extractor.extract_squares(normalized_board)

        board_matrix: List[List[Optional[str]]] = [[None for _ in range(8)] for _ in range(8)]
        confidence_matrix: List[List[float]] = [[0.0 for _ in range(8)] for _ in range(8)]
        template_matrix: List[List[str]] = [["" for _ in range(8)] for _ in range(8)]

        for square in squares:
            square_bg = "light" if (square.row + square.col) % 2 == 0 else "dark"
            result = self.piece_classifier.classify_square(square.image, square_bg)
            board_matrix[square.row][square.col] = result.label
            confidence_matrix[square.row][square.col] = result.confidence
            template_matrix[square.row][square.col] = result.template_name

        return BoardClassificationResult(
            board_matrix=board_matrix,
            confidence_matrix=confidence_matrix,
            template_matrix=template_matrix,
            debug={
                "num_squares": len(squares),
            },
        )