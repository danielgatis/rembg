import os
from typing import Any

import numpy as np
from PIL import Image
from PIL.Image import Image as PILImage

from .. import download
from .base import BaseSession


class DisSession(BaseSession):
    def predict(self, img: PILImage, *args: Any, **kwargs: Any) -> list[PILImage]:
        """
        Predicts the mask image for the input image.

        This method takes a PILImage object as input and returns a list of PILImage
        objects as output. It performs several image processing operations to generate
        the mask image.

        Parameters:
            img (PILImage): The input image.

        Returns:
            List[PILImage]: A list of PILImage objects representing the generated mask
                image.
        """
        ort_outs = self.inner_session.run(
            None,
            self.normalize(img, (0.5, 0.5, 0.5), (1.0, 1.0, 1.0), (1024, 1024)),
        )

        pred = ort_outs[0][:, 0, :, :]

        pred = self.stretch_probabilities(pred)
        pred = np.squeeze(pred)

        mask = Image.fromarray((pred * 255).astype("uint8"), mode="L")
        mask = mask.resize(img.size, Image.Resampling.LANCZOS)

        return [mask]

    @classmethod
    def download_models(cls, *args: Any, **kwargs: Any) -> str:
        """
        Downloads the pre-trained model file.

        This class method downloads the pre-trained model file from a specified URL.

        Parameters:
            args: Additional positional arguments.
            kwargs: Additional keyword arguments.

        Returns:
            str: The path to the downloaded model file.
        """
        fname = f"{cls.name(*args, **kwargs)}.onnx"
        existing = cls.resolve_existing(fname, *args, **kwargs)
        if existing is not None:
            return existing

        download.retrieve(
            "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx",
            (
                None
                if cls.checksum_disabled(*args, **kwargs)
                else "md5:fc16ebd8b0c10d971d3513d564d01e29"
            ),
            fname=fname,
            path=cls.model_dir(*args, **kwargs),
            progressbar=True,
        )

        return os.path.join(cls.model_dir(*args, **kwargs), fname)

    @classmethod
    def name(cls, *args: Any, **kwargs: Any) -> str:
        """
        Returns the name of the model.

        This class method returns the name of the model.

        Parameters:
            args: Additional positional arguments.
            kwargs: Additional keyword arguments.

        Returns:
            str: The name of the model.
        """
        return "isnet-general-use"
