from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np


@dataclass
class SquareData:
    row: int
    col: int
    bbox: Tuple[int, int, int, int]
    image: np.ndarray


class SquareExtractor:
    def __init__(self, board_size: int = 800) -> None:
        self.board_size = board_size
        self.cell_size = board_size // 8

    def extract_squares(self, board_image: np.ndarray) -> List[SquareData]:
        h, w = board_image.shape[:2]
        if h != self.board_size or w != self.board_size:
            raise ValueError(
                f"Expected board image {self.board_size}x{self.board_size}, got {w}x{h}"
            )

        squares: List[SquareData] = []

        for row in range(8):
            for col in range(8):
                x1 = col * self.cell_size
                y1 = row * self.cell_size
                x2 = x1 + self.cell_size
                y2 = y1 + self.cell_size

                square_img = board_image[y1:y2, x1:x2].copy()
                squares.append(
                    SquareData(
                        row=row,
                        col=col,
                        bbox=(x1, y1, self.cell_size, self.cell_size),
                        image=square_img,
                    )
                )

        return squares