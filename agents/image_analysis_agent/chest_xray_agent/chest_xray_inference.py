import logging
import os
import numpy as np
import skimage.io
import skimage.transform
import torch
import torchvision.transforms
import torchxrayvision as xrv
from utils.device_manager import get_device

logger = logging.getLogger(__name__)

# Pathology slots that are untrained in NIH weights — always output 0.5, ignore them
_UNTRAINED_SLOTS = {'', 'Lung Lesion', 'Fracture', 'Lung Opacity', 'Enlarged Cardiomediastinum'}


class ChestXRayInference:
    def __init__(self, model_path=None, device=None):
        self.device = torch.device(device) if device else get_device()
        logger.info(f"Using device: {self.device}")

        # Keep inference deterministic across CPU/GPU as much as PyTorch allows.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)

        self.model = None
        if not model_path or not os.path.exists(model_path):
            raise FileNotFoundError(f"Chest X-ray model not found at {model_path}. Please ensure the model file exists locally.")
        
        try:
            self.model = xrv.models.get_model(
                "densenet121-res224-nih",
                weights_filename=model_path  # loads from local .pt file, no internet needed
            )
        except TypeError:
            self.model = xrv.models.get_model("densenet121-res224-nih")
        
        self.model = self.model.to(self.device)
        logger.info(f"Model loaded from: {os.path.abspath(model_path)}")
        self.model.eval()
        logger.info("Model loaded successfully (TorchXRayVision DenseNet121-NIH)")

    def predict(self, image_path: str) -> dict:
        # --- Preprocess ---
        img = skimage.io.imread(image_path)
        img = xrv.datasets.normalize(img, 255)
        if img.ndim == 3:
            img = img[:, :, 0]           # keep grayscale channel only
        img = img[None, :, :]            # add channel dim → (1, H, W)
        transform = torchvision.transforms.Compose([xrv.datasets.XRayCenterCrop()])
        img = transform(img)
        img = skimage.transform.resize(
            img,
            (1, 224, 224),
            preserve_range=True,
            anti_aliasing=True,
        ).astype(np.float32)

        # --- Inference ---
        with torch.no_grad():
            tensor = torch.from_numpy(img).unsqueeze(0).to(self.device, dtype=torch.float32)  # (1, 1, 224, 224)
            preds = self.model(tensor).detach().to("cpu")[0]  # (18,)

        # --- Parse results ---
        scores = {
            k: round(float(v), 4)
            for k, v in zip(self.model.pathologies, preds.detach().numpy())
            if k not in _UNTRAINED_SLOTS
        }

        # For multi-label classification, sort ALL findings and take top 5, regardless of threshold
        all_sorted = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        sorted_findings = all_sorted[:5]  # Return top 5 findings for multi-label context

        if sorted_findings:
            top_finding = sorted_findings[0][0]
            top_score   = sorted_findings[0][1]
        else:
            top_finding = "Normal"
            top_score   = 0.0

        logger.info(f"Predicted Class: {top_finding} ({top_score:.3f})")

        return {
            "predicted_class": top_finding,        # replaces old string return
            "confidence":      round(top_score * 100, 1),
            "all_findings":    sorted_findings,    # list of (name, score) tuples
        }


# Backwards compatibility for existing imports elsewhere in the app.
ChestXRayClassification = ChestXRayInference
