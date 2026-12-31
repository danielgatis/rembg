"""Stand-ins for model sessions, so that unit tests need no download."""

from PIL import Image


class FullMaskSession:
    """Keeps the whole image."""

    def predict(self, img, *args, **kwargs):
        return [Image.new("L", img.size, 255)]


class HalfMaskSession:
    """Keeps the left half of the image."""

    def predict(self, img, *args, **kwargs):
        mask = Image.new("L", img.size)
        mask.paste(255, (0, 0, img.width // 2, img.height))
        return [mask]
