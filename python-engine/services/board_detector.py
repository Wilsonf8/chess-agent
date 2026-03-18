from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


BBox = Tuple[int, int, int, int]  # x, y, w, h


@dataclass
class BoardDetectionResult:
    board_detected: bool
    bbox: Optional[BBox] = None
    confidence: float = 0.0
    cropped_board: Optional[np.ndarray] = None
    normalized_board: Optional[np.ndarray] = None
    debug_image: Optional[np.ndarray] = None
    debug: Dict[str, Any] = field(default_factory=dict)


class BoardDetector:
    """
    Detect a chessboard from a full screenshot.

    Strategy:
    1. Find square-ish candidate regions via contours.
    2. Score each candidate by:
       - square-ness
       - area reasonableness
       - internal edge density
       - 8x8 alternating color pattern consistency
    3. Normalize best candidate to fixed size.
    4. Return crop, bbox, confidence, and debug metadata.

    This is tuned for screenshots similar to Chess.com boards and is meant
    for static screenshot analysis / study workflows.
    """

    def __init__(
        self,
        normalized_size: int = 800,
        min_area_ratio: float = 0.04,
        max_area_ratio: float = 0.70,
        square_tolerance: float = 0.12,
        pattern_weight: float = 0.55,
        shape_weight: float = 0.20,
        edge_weight: float = 0.15,
        area_weight: float = 0.10,
        min_accept_confidence: float = 0.58,
    ) -> None:
        self.normalized_size = normalized_size
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio
        self.square_tolerance = square_tolerance
        self.pattern_weight = pattern_weight
        self.shape_weight = shape_weight
        self.edge_weight = edge_weight
        self.area_weight = area_weight
        self.min_accept_confidence = min_accept_confidence

    def detect(self, image: np.ndarray) -> BoardDetectionResult:
        if image is None or image.size == 0:
            return BoardDetectionResult(
                board_detected=False,
                debug={"error": "Empty or invalid image."},
            )

        original = image.copy()
        img_h, img_w = original.shape[:2]
        image_area = float(img_h * img_w)

        gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        contour_candidates = self._find_contour_candidates(blurred, image_area)
        scored_candidates: List[Dict[str, Any]] = []

        for bbox in contour_candidates:
            score_data = self._score_candidate(original, gray, bbox, image_area)
            scored_candidates.append(score_data)

        # Fallback: if contour route found nothing strong, try a coarse search
        # over square windows in central-ish regions.
        if not scored_candidates or max(c["score"] for c in scored_candidates) < self.min_accept_confidence:
            fallback_candidates = self._find_fallback_candidates(original)
            for bbox in fallback_candidates:
                score_data = self._score_candidate(original, gray, bbox, image_area)
                scored_candidates.append(score_data)

        if not scored_candidates:
            return BoardDetectionResult(
                board_detected=False,
                debug={
                    "reason": "No viable candidates found.",
                    "num_contour_candidates": len(contour_candidates),
                },
            )

        scored_candidates.sort(key=lambda x: x["score"], reverse=True)
        best = scored_candidates[0]
        best_bbox: BBox = best["bbox"]

        x, y, w, h = best_bbox
        cropped = original[y:y + h, x:x + w]
        normalized = cv2.resize(
            cropped,
            (self.normalized_size, self.normalized_size),
            interpolation=cv2.INTER_AREA,
        )

        debug_img = self._draw_debug_image(original, scored_candidates[:5], best_bbox)

        detected = best["score"] >= self.min_accept_confidence

        return BoardDetectionResult(
            board_detected=detected,
            bbox=best_bbox if detected else None,
            confidence=float(best["score"]) if detected else 0.0,
            cropped_board=cropped if detected else None,
            normalized_board=normalized if detected else None,
            debug_image=debug_img,
            debug={
                "best_candidate": best,
                "top_candidates": scored_candidates[:5],
                "num_candidates_total": len(scored_candidates),
                "num_contour_candidates": len(contour_candidates),
                "normalized_size": self.normalized_size,
                "min_accept_confidence": self.min_accept_confidence,
            },
        )

    def detect_from_path(self, image_path: str | Path) -> BoardDetectionResult:
        image = cv2.imread(str(image_path))
        return self.detect(image)

    def save_debug_artifacts(
        self,
        result: BoardDetectionResult,
        output_dir: str | Path,
        prefix: str = "board_detect",
    ) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if result.debug_image is not None:
            cv2.imwrite(str(output_dir / f"{prefix}_debug_bbox.png"), result.debug_image)

        if result.cropped_board is not None:
            cv2.imwrite(str(output_dir / f"{prefix}_crop.png"), result.cropped_board)

        if result.normalized_board is not None:
            cv2.imwrite(str(output_dir / f"{prefix}_normalized.png"), result.normalized_board)

    def _find_contour_candidates(self, gray: np.ndarray, image_area: float) -> List[BBox]:
        edges = cv2.Canny(gray, 50, 150)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates: List[BBox] = []
        seen = set()

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            area_ratio = area / image_area

            if area_ratio < self.min_area_ratio or area_ratio > self.max_area_ratio:
                continue

            aspect_ratio = w / float(h)
            if abs(1.0 - aspect_ratio) > self.square_tolerance:
                continue

            # Slightly tighten to avoid tiny duplicates later
            key = (
                int(round(x / 10) * 10),
                int(round(y / 10) * 10),
                int(round(w / 10) * 10),
                int(round(h / 10) * 10),
            )
            if key not in seen:
                seen.add(key)
                candidates.append((x, y, w, h))

        return candidates

    def _find_fallback_candidates(self, image: np.ndarray) -> List[BBox]:
        """
        Coarse fallback search for large square regions.
        Not fast enough for production loops, but useful for screenshots.
        """
        h, w = image.shape[:2]
        candidates: List[BBox] = []

        # Search a few likely square sizes based on screenshot dimensions
        side_lengths = [
            int(min(w, h) * 0.35),
            int(min(w, h) * 0.42),
            int(min(w, h) * 0.50),
            int(min(w, h) * 0.58),
        ]
        side_lengths = sorted(set(s for s in side_lengths if s > 200))

        # More likely to be left/center than far-right on Chess.com layouts
        x_positions = [int(w * p) for p in (0.08, 0.14, 0.20, 0.25, 0.30)]
        y_positions = [int(h * p) for p in (0.10, 0.16, 0.22, 0.28)]

        for side in side_lengths:
            for x in x_positions:
                for y in y_positions:
                    x2 = min(x + side, w)
                    y2 = min(y + side, h)
                    cw = x2 - x
                    ch = y2 - y
                    if cw < 200 or ch < 200:
                        continue
                    if abs(cw - ch) > 5:
                        continue
                    candidates.append((x, y, cw, ch))

        return candidates

    def _score_candidate(
        self,
        original_bgr: np.ndarray,
        gray: np.ndarray,
        bbox: BBox,
        image_area: float,
    ) -> Dict[str, Any]:
        x, y, w, h = bbox

        roi_gray = gray[y:y + h, x:x + w]
        roi_bgr = original_bgr[y:y + h, x:x + w]

        if roi_gray.size == 0 or roi_bgr.size == 0:
            return {
                "bbox": bbox,
                "score": 0.0,
                "shape_score": 0.0,
                "area_score": 0.0,
                "edge_score": 0.0,
                "pattern_score": 0.0,
            }

        # Shape score
        aspect_ratio = w / float(h)
        shape_score = max(0.0, 1.0 - (abs(1.0 - aspect_ratio) / self.square_tolerance))
        shape_score = float(np.clip(shape_score, 0.0, 1.0))

        # Area score: prefer moderately large square regions, not too tiny / not too huge
        area_ratio = (w * h) / image_area
        target_area = 0.18
        area_score = 1.0 - min(abs(area_ratio - target_area) / target_area, 1.0)
        area_score = float(np.clip(area_score, 0.0, 1.0))

        # Edge score
        edges = cv2.Canny(roi_gray, 50, 150)
        edge_density = float(np.count_nonzero(edges)) / float(edges.size)
        # Empirical normalization for screenshot UI content
        edge_score = float(np.clip(edge_density / 0.12, 0.0, 1.0))

        # Pattern score
        pattern_score, pattern_debug = self._compute_chessboard_pattern_score(roi_bgr)

        score = (
            self.pattern_weight * pattern_score
            + self.shape_weight * shape_score
            + self.edge_weight * edge_score
            + self.area_weight * area_score
        )
        score = float(np.clip(score, 0.0, 1.0))

        return {
            "bbox": bbox,
            "score": score,
            "shape_score": shape_score,
            "area_score": area_score,
            "edge_score": edge_score,
            "pattern_score": pattern_score,
            "pattern_debug": pattern_debug,
        }

    def _compute_chessboard_pattern_score(self, roi_bgr: np.ndarray) -> Tuple[float, Dict[str, Any]]:
        """
        Verify whether a candidate region looks like an 8x8 alternating chessboard.

        Approach:
        - normalize ROI to fixed square
        - compute per-cell brightness and color summary
        - compare checkerboard parity groups
        - reward strong alternating contrast and low within-group variance
        """
        norm = cv2.resize(
            roi_bgr,
            (self.normalized_size, self.normalized_size),
            interpolation=cv2.INTER_AREA,
        )

        cell = self.normalized_size // 8
        if cell <= 0:
            return 0.0, {"error": "Invalid normalized cell size."}

        gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)

        cell_means = np.zeros((8, 8), dtype=np.float32)
        cell_stds = np.zeros((8, 8), dtype=np.float32)

        for r in range(8):
            for c in range(8):
                y1, y2 = r * cell, (r + 1) * cell
                x1, x2 = c * cell, (c + 1) * cell

                patch = gray[y1:y2, x1:x2]

                # Use central area to reduce piece-edge / coordinate-label interference
                pad = max(2, cell // 6)
                inner = patch[pad:-pad, pad:-pad] if patch.shape[0] > 2 * pad and patch.shape[1] > 2 * pad else patch

                cell_means[r, c] = float(inner.mean())
                cell_stds[r, c] = float(inner.std())

        parity0_vals = []
        parity1_vals = []

        for r in range(8):
            for c in range(8):
                if (r + c) % 2 == 0:
                    parity0_vals.append(cell_means[r, c])
                else:
                    parity1_vals.append(cell_means[r, c])

        parity0_vals = np.array(parity0_vals, dtype=np.float32)
        parity1_vals = np.array(parity1_vals, dtype=np.float32)

        mean0 = float(parity0_vals.mean())
        mean1 = float(parity1_vals.mean())
        std0 = float(parity0_vals.std())
        std1 = float(parity1_vals.std())

        # Contrast between alternating squares
        group_contrast = abs(mean0 - mean1)

        # Within-group consistency
        consistency_score = 1.0 - min((std0 + std1) / 90.0, 1.0)
        consistency_score = float(np.clip(consistency_score, 0.0, 1.0))

        # Local alternation check row-by-row and col-by-col
        row_alt_scores = []
        for r in range(8):
            diffs = []
            for c in range(7):
                diffs.append(abs(float(cell_means[r, c]) - float(cell_means[r, c + 1])))
            row_alt_scores.append(np.mean(diffs))

        col_alt_scores = []
        for c in range(8):
            diffs = []
            for r in range(7):
                diffs.append(abs(float(cell_means[r, c]) - float(cell_means[r + 1, c])))
            col_alt_scores.append(np.mean(diffs))

        adjacency_contrast = float((np.mean(row_alt_scores) + np.mean(col_alt_scores)) / 2.0)

        # Piece presence can reduce perfect checker contrast, so keep this tolerant.
        contrast_score = float(np.clip(group_contrast / 60.0, 0.0, 1.0))
        adjacency_score = float(np.clip(adjacency_contrast / 45.0, 0.0, 1.0))

        # Detect rough square periodicity by comparing 2x2 parity repetition
        parity_grid = np.fromfunction(lambda r, c: (r + c) % 2, (8, 8), dtype=int)
        brighter_group = 0 if mean0 > mean1 else 1
        predicted_light = (parity_grid == brighter_group).astype(np.uint8)

        actual_light = (cell_means > ((mean0 + mean1) / 2.0)).astype(np.uint8)
        parity_match = float((predicted_light == actual_light).mean())

        pattern_score = (
            0.38 * contrast_score
            + 0.26 * adjacency_score
            + 0.22 * consistency_score
            + 0.14 * parity_match
        )
        pattern_score = float(np.clip(pattern_score, 0.0, 1.0))

        debug = {
            "mean_parity0": mean0,
            "mean_parity1": mean1,
            "std_parity0": std0,
            "std_parity1": std1,
            "group_contrast": group_contrast,
            "adjacency_contrast": adjacency_contrast,
            "contrast_score": contrast_score,
            "adjacency_score": adjacency_score,
            "consistency_score": consistency_score,
            "parity_match": parity_match,
        }
        return pattern_score, debug

    def _draw_debug_image(
        self,
        image: np.ndarray,
        top_candidates: List[Dict[str, Any]],
        best_bbox: BBox,
    ) -> np.ndarray:
        debug_img = image.copy()

        for i, cand in enumerate(top_candidates):
            x, y, w, h = cand["bbox"]
            score = cand["score"]

            if cand["bbox"] == best_bbox:
                color = (0, 255, 0)
                thickness = 3
            else:
                color = (0, 165, 255)
                thickness = 2

            cv2.rectangle(debug_img, (x, y), (x + w, y + h), color, thickness)
            cv2.putText(
                debug_img,
                f"{i + 1}:{score:.2f}",
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

        return debug_img


if __name__ == "__main__":
    # Example manual test:
    # python board_detector.py /path/to/screenshot.png
    import json
    import sys

    if len(sys.argv) < 2:
        print("Usage: python board_detector.py /path/to/screenshot.png")
        sys.exit(1)

    image_path = sys.argv[1]
    detector = BoardDetector()
    result = detector.detect_from_path(image_path)

    print(
        json.dumps(
            {
                "board_detected": result.board_detected,
                "bbox": result.bbox,
                "confidence": result.confidence,
                "debug": result.debug,
            },
            indent=2,
            default=str,
        )
    )

    out_dir = Path("debug")
    detector.save_debug_artifacts(result, out_dir, prefix="manual_test")
    print(f"Saved debug artifacts to: {out_dir.resolve()}")