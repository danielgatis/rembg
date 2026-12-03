from typing import List

import numpy as np
import pooch
from PIL import Image
from PIL.Image import Image as PILImage

from .base import BaseSession


class Ben3Session(BaseSession):
    """Prama's open BEN3 foreground mask generator."""

    def __init__(self, model_name, sess_opts, *args, **kwargs):
        try:
            import cv2
        except ImportError as exc:
            raise ImportError("BEN3 requires OpenCV. Install rembg[ben3].") from exc

        self._cv2 = cv2
        super().__init__(model_name, sess_opts, *args, **kwargs)

    def predict(self, img: PILImage, *args, **kwargs) -> List[PILImage]:
        cv2 = self._cv2
        rgb = np.asarray(img.convert("RGB"))
        resized = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_LANCZOS4)
        pixels = resized.astype(np.float32) / 255.0
        pixels -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
        pixels /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
        batch = pixels.transpose(2, 0, 1)[None]
        # The export already selects the best hypothesis and applies sigmoid.
        alpha = self.inner_session.run(["alpha"], {"input": batch})[0][0, 0]
        mask = cv2.resize(alpha, img.size, interpolation=cv2.INTER_LINEAR)
        return [Image.fromarray(np.rint(np.clip(mask, 0, 1) * 255).astype(np.uint8))]

    @classmethod
    def download_models(cls, *args, **kwargs):
        model_dir = cls.model_dir(*args, **kwargs)
        # Keep the encoder's license alongside the downloaded weights.
        pooch.retrieve(
            "https://raw.githubusercontent.com/facebookresearch/dinov3/"
            "6876159a11b4df116f30f667f8c9888617df0751/LICENSE.md",
            known_hash="sha256:25d122eb8f5b880fd23c736fb6ea8018ee45c12237e00b8a86d14c653904999e",
            fname="DINOv3-LICENSE.md",
            path=model_dir,
        )
        return pooch.retrieve(
            "https://huggingface.co/Crealika/BEN3-ONNX/resolve/"
            "39eec8b229faabf547c4952993288dcf81dc3309/ben3.onnx",
            known_hash=(
                None
                if cls.checksum_disabled(*args, **kwargs)
                else "sha256:798ff57f5cd8eef08eb8475f663369644ace44af14e2f3f261146e2322379af2"
            ),
            fname="ben3.onnx",
            path=model_dir,
            progressbar=True,
        )

    @classmethod
    def name(cls, *args, **kwargs):
        return "ben3"
