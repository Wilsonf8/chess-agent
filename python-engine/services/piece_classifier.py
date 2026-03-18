from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple
import cv2
import numpy as np


@dataclass
class ClassificationResult:
    label: Optional[str]
    confidence: float
    template_name: str


class PieceClassifier:
    def __init__(
        self,
        template_dir: str | Path,
        template_size: int = 100,
        min_confidence: float = 0.40,
        empty_variance_threshold: float = 300.0,
    ) -> None:
        self.template_dir = Path(template_dir)
        self.template_size = template_size
        self.min_confidence = min_confidence
        self.empty_variance_threshold = empty_variance_threshold
        self.templates: Dict[str, np.ndarray] = {}
        self.templates_by_bg: Dict[str, Dict[str, np.ndarray]] = {"light": {}, "dark": {}}
        self._load_templates()

    def _load_templates(self) -> None:
        if not self.template_dir.exists():
            raise FileNotFoundError(f"Template dir not found: {self.template_dir}")

        for path in self.template_dir.glob("*.png"):
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            img = cv2.resize(img, (self.template_size, self.template_size))
            name = path.stem
            self.templates[name] = img

            # Group by background color suffix
            if name.endswith("_light"):
                self.templates_by_bg["light"][name] = img
            elif name.endswith("_dark"):
                self.templates_by_bg["dark"][name] = img

        if not self.templates:
            raise ValueError(f"No templates loaded from {self.template_dir}")

    def classify_square(self, square_image: np.ndarray, square_bg: str = "light") -> ClassificationResult:
        square_resized = cv2.resize(square_image, (self.template_size, self.template_size))

        # Step 2: Variance-based empty pre-filter
        gray = cv2.cvtColor(square_resized, cv2.COLOR_BGR2GRAY)
        variance = float(np.var(gray))
        if variance < self.empty_variance_threshold:
            return ClassificationResult(label=None, confidence=1.0, template_name=f"empty_{square_bg}")

        # Step 1 & 4: Background-aware template matching with edge similarity
        bg_templates = self.templates_by_bg.get(square_bg, self.templates)

        best_name = ""
        best_score = -1.0

        for name, template in bg_templates.items():
            pixel_score = self._similarity(square_resized, template)
            edge_score = self._edge_similarity(square_resized, template)
            score = 0.6 * pixel_score + 0.4 * edge_score
            if score > best_score:
                best_score = score
                best_name = name

        # Step 3: Confidence threshold
        if best_score < self.min_confidence:
            return ClassificationResult(label=None, confidence=best_score, template_name=f"empty_{square_bg}")

        label = self._template_name_to_label(best_name)
        return ClassificationResult(
            label=label,
            confidence=float(best_score),
            template_name=best_name,
        )

    def _similarity(self, img1: np.ndarray, img2: np.ndarray) -> float:
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

        result = cv2.matchTemplate(gray1, gray2, cv2.TM_CCOEFF_NORMED)
        return float(result[0, 0])

    def _edge_similarity(self, img1: np.ndarray, img2: np.ndarray) -> float:
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        edges1 = cv2.Canny(gray1, 50, 150)
        edges2 = cv2.Canny(gray2, 50, 150)
        result = cv2.matchTemplate(edges1, edges2, cv2.TM_CCOEFF_NORMED)
        return float(result[0, 0])

    def _template_name_to_label(self, template_name: str) -> Optional[str]:
        if template_name.startswith("empty_"):
            return None

        # examples: wP_light, bK_dark
        piece_code = template_name.split("_")[0]
        return piece_code
