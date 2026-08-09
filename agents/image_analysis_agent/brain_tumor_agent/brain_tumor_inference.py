import tf_keras
import numpy as np
import json
import logging
from PIL import Image

logger = logging.getLogger(__name__)


def _softmax_temperature_scale(probs: np.ndarray, temperature: float = 2.7, eps: float = 1e-6) -> np.ndarray:
    """Apply light post-hoc temperature scaling to reduce overconfidence without aggressive calibration."""
    p = np.clip(probs.astype(np.float64), eps, 1.0)
    p = p / np.sum(p)
    scaled = np.power(p, 1.0 / temperature)
    scaled = scaled / np.sum(scaled)
    return scaled.astype(np.float32)

# Severity context for LLM report
TUMOR_CONTEXT = {
    "glioma":    "Gliomas are tumors that arise from glial cells in the brain or spine. They range from low-grade (slow-growing) to high-grade (aggressive). Urgent further evaluation is required.",
    "meningioma":"Meningiomas arise from the meninges surrounding the brain and spinal cord. Most are benign and slow-growing, but location can make them serious.",
    "pituitary": "Pituitary tumors develop in the pituitary gland. Most are benign adenomas but can affect hormone production and vision.",
    "notumor":   "No tumor detected in the MRI scan. The brain tissue appears normal based on this analysis.",
}

class BrainTumorInference:
    def __init__(self, model_path: str, classes_path: str = None):
        logger.info("Using device: cpu")
        self.model = tf_keras.models.load_model(model_path)

        # Load class order saved during training
        if classes_path:
            with open(classes_path, "r") as f:
                self.class_names = json.load(f)
        else:
            # Fallback order matching standard Brain Tumor MRI dataset
            self.class_names = ["glioma", "meningioma", "notumor", "pituitary"]

        logger.info(f"Brain tumor model loaded. Classes: {self.class_names}")

    def preprocess(self, image_path: str) -> np.ndarray:
        img = Image.open(image_path).convert("RGB")
        img = img.resize((299, 299))
        arr = np.array(img, dtype=np.float32) / 255.0
        return np.expand_dims(arr, axis=0)  # (1, 224, 224, 3)

    def predict(self, image_path: str) -> dict:
        tensor = self.preprocess(image_path)
        preds  = self.model.predict(tensor, verbose=0)[0]  # (4,)
        calibrated_preds = _softmax_temperature_scale(np.array(preds, dtype=np.float32))

        scores = {
            name: round(float(score), 4)
            for name, score in zip(self.class_names, calibrated_preds)
        }
        sorted_findings = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        raw_sorted_findings = sorted(
            [(name, round(float(score), 4)) for name, score in zip(self.class_names, preds)],
            key=lambda x: x[1],
            reverse=True,
        )

        top_class      = sorted_findings[0][0]
        top_confidence = round(sorted_findings[0][1] * 100, 1)
        raw_top_confidence = round(raw_sorted_findings[0][1] * 100, 1)

        logger.info(f"Predicted Class: {top_class} (raw={raw_top_confidence}%, calibrated={top_confidence}%)")

        return {
            "predicted_class": top_class,
            "confidence":      top_confidence,
            "all_findings":    sorted_findings,
            "clinical_context": TUMOR_CONTEXT.get(top_class, ""),
            "raw_confidence": raw_top_confidence,
        }


# Alias for import compatibility
BrainTumorClassification = BrainTumorInference