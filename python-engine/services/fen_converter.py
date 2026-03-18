from dataclasses import dataclass
from typing import Dict, List, Optional

import chess


PIECE_CODE_TO_CHESS_PIECE: Dict[str, chess.Piece] = {
    "wP": chess.Piece(chess.PAWN, chess.WHITE),
    "wR": chess.Piece(chess.ROOK, chess.WHITE),
    "wN": chess.Piece(chess.KNIGHT, chess.WHITE),
    "wB": chess.Piece(chess.BISHOP, chess.WHITE),
    "wQ": chess.Piece(chess.QUEEN, chess.WHITE),
    "wK": chess.Piece(chess.KING, chess.WHITE),
    "bP": chess.Piece(chess.PAWN, chess.BLACK),
    "bR": chess.Piece(chess.ROOK, chess.BLACK),
    "bN": chess.Piece(chess.KNIGHT, chess.BLACK),
    "bB": chess.Piece(chess.BISHOP, chess.BLACK),
    "bQ": chess.Piece(chess.QUEEN, chess.BLACK),
    "bK": chess.Piece(chess.KING, chess.BLACK),
}


@dataclass
class FenResult:
    fen: str
    is_valid: bool
    error: Optional[str] = None


class FenConverter:
    def convert(
        self,
        board_matrix: List[List[Optional[str]]],
        active_color: str = "w",
    ) -> FenResult:
        board = chess.Board.empty()

        for row in range(8):
            for col in range(8):
                piece_code = board_matrix[row][col]
                if piece_code is None:
                    continue
                chess_piece = PIECE_CODE_TO_CHESS_PIECE.get(piece_code)
                if chess_piece is None:
                    continue
                square = chess.square(col, 7 - row)
                board.set_piece_at(square, chess_piece)

        board.turn = chess.WHITE if active_color == "w" else chess.BLACK
        board.set_castling_fen("KQkq")
        board.ep_square = None
        board.halfmove_clock = 0
        board.fullmove_number = 1

        status = board.status()
        is_valid = status == chess.STATUS_VALID
        error = None if is_valid else str(status)

        return FenResult(fen=board.fen(), is_valid=is_valid, error=error)
