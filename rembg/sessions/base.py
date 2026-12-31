import os
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image
from PIL.Image import Image as PILImage

# A provider name, or a (name, options) pair, as onnxruntime takes them.
Provider = str | tuple[str, dict[str, Any]]

# Below this peak probability, the model found no subject in the image.
MIN_SUBJECT_PROBABILITY = 0.1


class BaseSession:
    """This is a base class for managing a session with a machine learning model."""

    def __init__(
        self, model_name: str, sess_opts: ort.SessionOptions, *args: Any, **kwargs: Any
    ) -> None:
        """Initialize an instance of the BaseSession class."""
        self.model_name = model_name

        providers = self._select_providers(kwargs, sess_opts)

        self.inner_session = ort.InferenceSession(
            str(self.__class__.download_models(*args, **kwargs)),
            sess_options=sess_opts,
            providers=providers,
        )

        self._warn_on_provider_fallback(providers)

    @staticmethod
    def _select_providers(
        kwargs: dict[str, Any], sess_opts: ort.SessionOptions | None = None
    ) -> list[Provider]:
        """Pop the caller's `providers` list, or pick the best one available.

        onnxruntime runs on CPU alone when no providers are passed, even when a
        GPU provider is installed, so every InferenceSession needs this list.

        The exception is when `sess_opts` already chooses the providers, for
        example with `set_provider_selection_policy()`. A list passed here
        would override that choice, so the result is empty.
        """
        if "providers" in kwargs and isinstance(kwargs["providers"], list):
            # onnxruntime only takes (name, options) as a tuple, but JSON from
            # the CLI's --extras can only spell it as a list.
            return [
                tuple(p) if isinstance(p, list) else p for p in kwargs.pop("providers")
            ]

        # onnxruntime 1.22 has no `has_providers`.
        has_providers = getattr(sess_opts, "has_providers", None)
        if has_providers is not None and has_providers():
            return []

        device_type = ort.get_device()
        if (
            device_type == "GPU"
            and "CUDAExecutionProvider" in ort.get_available_providers()
        ):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if (
            device_type[0:3] == "GPU"
            and "ROCMExecutionProvider" in ort.get_available_providers()
        ):
            return ["ROCMExecutionProvider", "CPUExecutionProvider"]
        if "OpenVINOExecutionProvider" in ort.get_available_providers():
            return ["OpenVINOExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    @staticmethod
    def _accelerated_providers(providers: Sequence[Provider]) -> list[str]:
        names = [p if isinstance(p, str) else p[0] for p in providers]
        return [name for name in names if name != "CPUExecutionProvider"]

    def _warn_on_provider_fallback(
        self, requested: Sequence[Provider], sessions: Sequence[Any] | None = None
    ) -> None:
        """Warn when an accelerator was asked for but a session runs on CPU.

        `get_available_providers()` lists a provider whenever its shim ships
        with onnxruntime, even if the CUDA/cuDNN libraries it links against are
        absent. Session creation then logs to stderr and quietly falls back to
        CPU, so inference is 10-20x slower with no signal in Python. Compare
        what was asked for against what the session actually got.

        `sessions` defaults to `inner_session`; pass every InferenceSession a
        subclass builds (SAM has an encoder and a decoder) to check them all.
        """
        wanted = self._accelerated_providers(requested)
        if not wanted:
            return

        if sessions is None:
            sessions = [self.inner_session]

        try:
            actives = [session.get_providers() for session in sessions]
        except Exception:  # pragma: no cover - defensive
            return

        if all(self._accelerated_providers(active) for active in actives):
            return

        warnings.warn(
            f"{', '.join(wanted)} was requested but the session is running on "
            "CPU. onnxruntime could not load the provider, usually because the "
            "matching CUDA/cuDNN runtime libraries are missing or are a "
            "different major version than the onnxruntime-gpu build. Inference "
            "will be slow. See the onnxruntime stderr output above for the "
            "specific library that failed to load.",
            RuntimeWarning,
            stacklevel=3,
        )

    def normalize(
        self,
        img: PILImage,
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
        size: tuple[int, int],
        *args: Any,
        **kwargs: Any,
    ) -> dict[str, np.ndarray]:
        im = img.convert("RGB").resize(size, Image.Resampling.LANCZOS)

        pixels = np.asarray(im)
        # Each RGB channel has only 256 possible values after resizing.
        levels = np.arange(256, dtype=np.float64) / max(pixels.max(), 1e-6)
        tensor = np.empty((1, 3, im.height, im.width), dtype=np.float32)
        for c in range(3):
            lookup = ((levels - mean[c]) / std[c]).astype(np.float32)
            tensor[0, c] = lookup[pixels[:, :, c]]
        return {self.inner_session.get_inputs()[0].name: tensor}

    @staticmethod
    def stretch_probabilities(pred: np.ndarray) -> np.ndarray:
        """Stretch a map of 0 to 1 probabilities to the full range.

        A map that is close to 0 everywhere means that the model found no
        subject. It is returned as it is: stretching it would turn noise into
        an opaque mask. Negative values are not probabilities (a custom model
        may return logits), so stretch them whenever the range is nonzero.
        """
        ma = np.max(pred)
        mi = np.min(pred)

        if mi >= 0 and ma < MIN_SUBJECT_PROBABILITY:
            return pred

        # A constant map has no range to stretch. Keep its probability and
        # bound custom model outputs before converting to an 8-bit mask.
        if ma == mi:
            return pred.clip(0, 1)

        stretched: np.ndarray = (pred - mi) / (ma - mi)
        return stretched

    def predict(self, img: PILImage, *args: Any, **kwargs: Any) -> list[PILImage]:
        raise NotImplementedError

    @classmethod
    def is_local(cls, *args: Any, **kwargs: Any) -> bool:
        """Whether inference runs on this machine.

        Return False for sessions that send the image to a remote service, so
        callers can tell the user their data leaves the machine.
        """
        return True

    @classmethod
    def requires_credentials(cls, *args: Any, **kwargs: Any) -> bool:
        """Whether constructing this session needs a credential.

        Sessions that return True cannot be instantiated from a bare model name,
        so interfaces that build sessions on the user's behalf should skip them
        rather than fail at construction time.
        """
        return False

    @classmethod
    def has_usage_cost(cls, *args: Any, **kwargs: Any) -> bool:
        """Whether each prediction bills the user.

        Batch entry points should warn before spending on a large run.
        """
        return False

    @classmethod
    def checksum_disabled(cls, *args: Any, **kwargs: Any) -> bool:
        return os.getenv("MODEL_CHECKSUM_DISABLED", None) is not None

    @classmethod
    def legacy_home(cls, *args: Any, **kwargs: Any) -> str:
        """The pre-0.0.0 flat model directory, kept for reading only.

        Models used to live directly in `~/.u2net`, whatever their architecture.
        Nothing is written here anymore, but existing downloads are still found
        so upgrading does not force a re-download.
        """
        return os.path.expanduser(
            os.getenv(
                "U2NET_HOME", os.path.join(os.getenv("XDG_DATA_HOME", "~"), ".u2net")
            )
        )

    @classmethod
    def rembg_home(cls, *args: Any, **kwargs: Any) -> str:
        """Root directory for rembg data.

        `U2NET_HOME` still wins when set, so anyone who already points it at a
        shared or pre-seeded directory keeps working.
        """
        if os.getenv("U2NET_HOME"):
            return cls.legacy_home(*args, **kwargs)

        xdg = os.getenv("XDG_DATA_HOME")
        default = os.path.join(xdg, "rembg") if xdg else os.path.join("~", ".rembg")

        return os.path.expanduser(os.getenv("REMBG_HOME", default))

    @classmethod
    def u2net_home(cls, *args: Any, **kwargs: Any) -> str:
        """Deprecated alias for `rembg_home`.

        Kept because third-party code calls it. New code should use
        `rembg_home` for the root or `model_dir` for a model's own directory.
        """
        return cls.rembg_home(*args, **kwargs)

    @classmethod
    def model_dir(cls, *args: Any, **kwargs: Any) -> str:
        """Directory holding this model's files: `<home>/models/<name>`."""
        return os.path.join(
            cls.rembg_home(*args, **kwargs), "models", cls.name(*args, **kwargs)
        )

    @classmethod
    def resolve_existing(cls, fname: str, *args: Any, **kwargs: Any) -> str | None:
        """Return an already-downloaded copy of `fname`, or None.

        Looks in the per-model directory first, then in the old flat layout, so
        a model downloaded by an earlier version is reused instead of fetched
        again.
        """
        candidates = [
            os.path.join(cls.model_dir(*args, **kwargs), fname),
            os.path.join(cls.legacy_home(*args, **kwargs), fname),
        ]

        for path in candidates:
            if os.path.exists(path):
                return path

        return None

    @classmethod
    def validate_model_path(cls, *args: Any, **kwargs: Any) -> str:
        """Resolve the caller's `model_path`, refusing anything outside the
        model directories.

        Both the current root and the legacy one are accepted, so a custom model
        that was placed under `~/.u2net` keeps loading after the move.
        """
        model_path = kwargs.get("model_path")
        if model_path is None:
            raise ValueError("model_path is required")

        # realpath, not abspath: a symlink inside the models directory must not
        # be able to point the check at a file outside it.
        abs_path: str = os.path.realpath(os.path.expanduser(model_path))

        allowed = [
            os.path.realpath(cls.rembg_home(*args, **kwargs)),
            os.path.realpath(cls.legacy_home(*args, **kwargs)),
        ]

        for root in allowed:
            if abs_path == root or abs_path.startswith(root + os.sep):
                return abs_path

        raise ValueError(
            f"model_path must be within the models directory: {allowed[0]}"
        )

    @classmethod
    def download_models(cls, *args: Any, **kwargs: Any) -> str | tuple[str, str]:
        raise NotImplementedError

    @classmethod
    def name(cls, *args: Any, **kwargs: Any) -> str:
        raise NotImplementedError
