import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
from services.board_detector import BoardDetector

IMAGE_PATH = "/Users/wilsonflores/projects/chess-agent/python-engine/tests/test-images/test-image-1.png"

def main():
    image = cv2.imread(IMAGE_PATH)
    if image is None:
        print("Failed to load image")
        return

    detector = BoardDetector()
    result = detector.detect(image)

    print("board_detected:", result.board_detected)
    print("bbox:", result.bbox)
    print("confidence:", result.confidence)
    print("debug:", result.debug)

    detector.save_debug_artifacts(result, "debug", prefix="test1")

if __name__ == "__main__":
    main()