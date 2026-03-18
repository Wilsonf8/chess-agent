import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
from services.board_detector import BoardDetector
from services.board_classifier import BoardClassifier

image = cv2.imread("/Users/wilsonflores/projects/chess-agent/python-engine/tests/test-images/test-image-1.png")

detector = BoardDetector()
detected = detector.detect(image)

if not detected.board_detected:
    print("No board detected")
    raise SystemExit

template_dir = str(Path(__file__).resolve().parent.parent / "templates")
classifier = BoardClassifier(template_dir=template_dir, board_size=800)
classified = classifier.classify_board(detected.normalized_board)

print(classified.board_matrix)
print(classified.confidence_matrix)