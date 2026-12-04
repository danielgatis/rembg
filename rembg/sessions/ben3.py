import os
from typing import List

import numpy as np
import pooch
from PIL import Image
from PIL.Image import Image as PILImage

from .base import BaseSession


class Ben3Session(BaseSession):
    """
    This class represents a BEN3 session, which is a subclass of BaseSession.

    BEN3 is Prama LLC's open foreground mask generator. The ONNX export already
    selects the best hypothesis and applies the sigmoid, so the output is the
    alpha mask in [0, 1].
    """

    def predict(self, img: PILImage, *args, **kwargs) -> List[PILImage]:
        """
        Predicts the output masks for the input image using the inner session.

        Parameters:
            img (PILImage): The input image.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            List[PILImage]: The list of output masks.
        """
        ort_outs = self.inner_session.run(
            None,
            self.normalize(
                img, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), (1024, 1024)
            ),
        )

        pred = np.clip(ort_outs[0][0, 0, :, :], 0, 1)

        mask = Image.fromarray((pred * 255).astype("uint8"), mode="L")
        mask = mask.resize(img.size, Image.Resampling.LANCZOS)

        return [mask]

    @classmethod
    def download_models(cls, *args, **kwargs):
        """
        Downloads the BEN3 model file from a specific URL and saves it.

        Parameters:
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            str: The path to the downloaded model file.
        """
        fname = f"{cls.name(*args, **kwargs)}.onnx"
        existing = cls.resolve_existing(fname, *args, **kwargs)
        if existing is not None:
            return existing

        pooch.retrieve(
            "https://huggingface.co/Crealika/BEN3-ONNX/resolve/"
            "39eec8b229faabf547c4952993288dcf81dc3309/ben3.onnx",
            (
                None
                if cls.checksum_disabled(*args, **kwargs)
                else "sha256:798ff57f5cd8eef08eb8475f663369644ace44af14e2f3f261146e2322379af2"
            ),
            fname=fname,
            path=cls.model_dir(*args, **kwargs),
            progressbar=True,
        )

        return os.path.join(cls.model_dir(*args, **kwargs), fname)

    @classmethod
    def name(cls, *args, **kwargs):
        """
        Returns the name of the BEN3 session.

        Parameters:
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            str: The name of the session.
        """
        return "ben3"
