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


@pytest.mark.parametrize("option", ["alpha_matting", "vitmatte"])
def test_refined_cutouts_keep_input_transparency(option, monkeypatch):
    monkeypatch.setattr("rembg.bg.vitmatte_alpha", lambda img, mask, **_: mask)
    img = Image.new("RGBA", (32, 32), (200, 90, 60, 255))
    img.putpixel((4, 16), (200, 90, 60, 0))

    result = remove(img, session=HalfMaskSession(), **{option: True})

    alpha = np.asarray(result)[:, :, 3]
    assert alpha[16, 4] == 0
    assert alpha[16, 5] == 255


def test_zero_erosion_keeps_a_hard_mask_edge():
    img = Image.new("RGB", (32, 32), (60, 60, 60))
    img.paste((215, 215, 215), (0, 0, 15, 32))
    session = HalfMaskSession()

    with np.errstate(invalid="raise", divide="raise"):
        result = remove(
            img, session=session, alpha_matting=True, alpha_matting_erode_size=0
        )

    np.testing.assert_array_equal(result.getchannel("A"), session.predict(img)[0])
