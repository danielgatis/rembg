import numpy as np
import pytest
from PIL import Image

from rembg import remove


class HalfMaskSession:
    def predict(self, img, *args, **kwargs):
        mask = Image.new("L", img.size)
        mask.paste(255, (0, 0, img.width // 2, img.height))
        return [mask]


@pytest.mark.parametrize("mode", ["L", "P", "La"])
def test_alpha_matting_refines_non_rgb_edges(mode):
    # The predicted mask includes two columns of background. Both columns
    # fall in the trimap's unknown band, so matting can recover the true edge.
    img = Image.new("L", (32, 32), 60)
    img.paste(215, (0, 0, 14, 32))
    img = img.convert("LA").convert("La") if mode == "La" else img.convert(mode)

    result = remove(
        img, session=HalfMaskSession(), alpha_matting=True, alpha_matting_erode_size=6
    )

    alpha = np.asarray(result)[:, :, 3]
    assert alpha[16, 13] > 200
    assert alpha[16, 15] < 50
