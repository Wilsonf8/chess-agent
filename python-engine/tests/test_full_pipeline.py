import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from services.board_classifier import BoardClassifier
from services.board_detector import BoardDetector
from services.fen_converter import FenConverter
from services.stockfish_service import StockfishService

IMAGE_PATH = str(Path(__file__).resolve().parent / "test-images" / "test-image-1.png")
TEMPLATE_DIR = str(Path(__file__).resolve().parent.parent / "templates")
EXPECTED_FEN = "rnbqkbnr/pp1ppp1p/6p1/2p5/4PP2/8/PPPP2PP/RNBQKBNR w KQkq - 0 1"


def main():
    # Step 1: Load image
    image = cv2.imread(IMAGE_PATH)
    if image is None:
        print(f"FAIL: Could not load image at {IMAGE_PATH}")
        return

    # Step 2: Detect board
    detector = BoardDetector()
    detection = detector.detect(image)
    print(f"Board detected: {detection.board_detected} (confidence: {detection.confidence:.2f})")
    if not detection.board_detected:
        print("FAIL: No board detected")
        return

    # Step 3: Classify pieces
    classifier = BoardClassifier(template_dir=TEMPLATE_DIR)
    classification = classifier.classify_board(detection.normalized_board)
    print("\nBoard matrix:")
    for row in classification.board_matrix:
        print("  ", [f"{p:>3}" if p else "  ." for p in row])

    # Step 4: Convert to FEN
    fen_result = FenConverter().convert(classification.board_matrix, active_color="w")
    print(f"\nFEN: {fen_result.fen}")
    print(f"Valid: {fen_result.is_valid}")
    if fen_result.error:
        print(f"Error: {fen_result.error}")

    if fen_result.fen == EXPECTED_FEN:
        print("FEN matches expected!")
    else:
        print(f"FEN mismatch!\n  Expected: {EXPECTED_FEN}\n  Got:      {fen_result.fen}")

    # Step 5: Stockfish analysis
    print("\nRunning Stockfish analysis...")
    analysis = StockfishService().analyze(fen_result.fen)
    if analysis.error:
        print(f"Stockfish error: {analysis.error}")
        return

    print(f"Depth: {analysis.depth}")
    print("Top moves:")
    for move in analysis.top_moves:
        score = f"mate in {move.mate_in}" if move.mate_in is not None else f"{move.score_centipawns} cp"
        print(f"  #{move.rank}: {move.san} ({move.uci}) — {score}")

    print("\nPipeline complete!")


if __name__ == "__main__":
    main()
