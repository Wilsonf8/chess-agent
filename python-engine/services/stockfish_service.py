from dataclasses import dataclass, field
from typing import List, Optional

import chess
import chess.engine


@dataclass
class MoveEvaluation:
    uci: str
    san: str
    score_centipawns: Optional[int]
    mate_in: Optional[int]
    rank: int


@dataclass
class AnalysisResult:
    fen: str
    top_moves: List[MoveEvaluation]
    depth: int
    error: Optional[str] = None


class StockfishService:
    def __init__(
        self,
        stockfish_path: str = "/opt/homebrew/bin/stockfish",
        default_depth: int = 20,
        default_num_moves: int = 3,
    ) -> None:
        self.stockfish_path = stockfish_path
        self.default_depth = default_depth
        self.default_num_moves = default_num_moves

    def analyze(
        self,
        fen: str,
        depth: Optional[int] = None,
        num_moves: Optional[int] = None,
    ) -> AnalysisResult:
        depth = depth or self.default_depth
        num_moves = num_moves or self.default_num_moves

        board = chess.Board(fen)

        try:
            with chess.engine.SimpleEngine.popen_uci(self.stockfish_path) as engine:
                results = engine.analyse(
                    board,
                    chess.engine.Limit(depth=depth),
                    multipv=num_moves,
                )
        except Exception as e:
            return AnalysisResult(
                fen=fen,
                top_moves=[],
                depth=depth,
                error=str(e),
            )

        top_moves: List[MoveEvaluation] = []
        for i, info in enumerate(results):
            move = info["pv"][0]
            score = info["score"].white()

            score_cp = score.score()
            mate_in = score.mate()

            top_moves.append(
                MoveEvaluation(
                    uci=move.uci(),
                    san=board.san(move),
                    score_centipawns=score_cp,
                    mate_in=mate_in,
                    rank=i + 1,
                )
            )

        return AnalysisResult(fen=fen, top_moves=top_moves, depth=depth)
