import os
from typing import Any

import numpy as np
from PIL import Image
from PIL.Image import Image as PILImage

from .. import download
from .base import BaseSession

palette1 = [
    0,
    0,
    0,
    255,
    255,
    255,
    0,
    0,
    0,
    0,
    0,
    0,
]

palette2 = [
    0,
    0,
    0,
    0,
    0,
    0,
    255,
    255,
    255,
    0,
    0,
    0,
]

palette3 = [
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    255,
    255,
    255,
]

palette4 = [
    0,
    0,
    0,
    255,
    255,
    255,
    255,
    255,
    255,
    255,
    255,
    255,
]


class Unet2ClothSession(BaseSession):
    def predict(self, img: PILImage, *args: Any, **kwargs: Any) -> list[PILImage]:
        """
        Predict the cloth category of an image.

        This method takes an image as input and predicts the cloth category of the
        image.
        The method uses the inner_session to make predictions using a pre-trained model.
        The predicted mask is then converted to an image and resized to match the size
        of the input image.
        Depending on the cloth category specified in the method arguments, the method
        applies different color palettes to the mask and appends the resulting images to
        a list.

        Parameters:
            img (PILImage): The input image.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            List[PILImage]: A list of images representing the predicted masks.
        """
        ort_outs = self.inner_session.run(
            None,
            self.normalize(
                img, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), (768, 768)
            ),
        )

        pred = np.argmax(ort_outs[0], axis=1, keepdims=True)
        pred = np.squeeze(pred, 0)
        pred = np.squeeze(pred, 0)

        mask = Image.fromarray(pred.astype("uint8"), mode="L")
        # The mask holds class labels, so it must not be interpolated: LANCZOS
        # turns a boundary between classes 1 and 3 into a line of class 2.
        mask = mask.resize(img.size, Image.Resampling.NEAREST)

        cloth_category = kwargs.get("cc") or kwargs.get("cloth_category")

        def category_mask(palette: list[int]) -> PILImage:
            # Each palette entry has equal R, G and B values. Map the labels
            # directly to luminance without a full-size RGB intermediate.
            levels = palette[::3]
            return mask.point(levels + [0] * (256 - len(levels)))

        if cloth_category == "upper":
            return [category_mask(palette1)]
        if cloth_category == "lower":
            return [category_mask(palette2)]
        if cloth_category == "full":
            return [category_mask(palette3)]
        if cloth_category == "attire":
            return [category_mask(palette4)]
        return [category_mask(p) for p in (palette1, palette2, palette3)]

    @classmethod
    def download_models(cls, *args: Any, **kwargs: Any) -> str:
        fname = f"{cls.name(*args, **kwargs)}.onnx"
        existing = cls.resolve_existing(fname, *args, **kwargs)
        if existing is not None:
            return existing

        download.retrieve(
            "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net_cloth_seg.onnx",
            (
                None
                if cls.checksum_disabled(*args, **kwargs)
                else "md5:2434d1f3cb744e0e49386c906e5a08bb"
            ),
            fname=fname,
            path=cls.model_dir(*args, **kwargs),
            progressbar=True,
        )

        return os.path.join(cls.model_dir(*args, **kwargs), fname)

    @classmethod
    def name(cls, *args: Any, **kwargs: Any) -> str:
        return "u2net_cloth_seg"
