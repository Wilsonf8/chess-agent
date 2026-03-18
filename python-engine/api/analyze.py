from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from services.board_classifier import BoardClassifier
from services.board_detector import BoardDetector
from services.fen_converter import FenConverter
from services.stockfish_service import StockfishService

router = APIRouter()

TEMPLATE_DIR = str(Path(__file__).resolve().parent.parent / "templates")


class MoveResponse(BaseModel):
    rank: int
    uci: str
    san: str
    score_centipawns: Optional[int]
    mate_in: Optional[int]


class AnalyzeResponse(BaseModel):
    fen: str
    fen_is_valid: bool
    top_moves: List[MoveResponse]
    board_matrix: List[List[Optional[str]]]
    analysis_depth: int


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze(
    file: UploadFile = File(...),
    active_color: str = Form("w"),
):
    if active_color not in ("w", "b"):
        raise HTTPException(status_code=422, detail="active_color must be 'w' or 'b'")

    contents = await file.read()
    np_array = np.frombuffer(contents, dtype=np.uint8)
    image = cv2.imdecode(np_array, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=422, detail="Could not decode image")

    detector = BoardDetector()
    detection = detector.detect(image)
    if not detection.board_detected:
        raise HTTPException(status_code=422, detail="No chessboard detected in image")

    classifier = BoardClassifier(template_dir=TEMPLATE_DIR)
    classification = classifier.classify_board(detection.normalized_board)

    fen_result = FenConverter().convert(classification.board_matrix, active_color)

    analysis = StockfishService().analyze(fen_result.fen)

    top_moves = [
        MoveResponse(
            rank=m.rank,
            uci=m.uci,
            san=m.san,
            score_centipawns=m.score_centipawns,
            mate_in=m.mate_in,
        )
        for m in analysis.top_moves
    ]

    return AnalyzeResponse(
        fen=fen_result.fen,
        fen_is_valid=fen_result.is_valid,
        top_moves=top_moves,
        board_matrix=classification.board_matrix,
        analysis_depth=analysis.depth,
    )
