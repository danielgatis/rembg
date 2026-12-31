from types import SimpleNamespace

import fastjsonschema
import numpy as np
import pytest
from PIL import Image

from rembg.sessions.sam import SamSession, apply_coords, get_input_points


@pytest.fixture
def decoder_inputs():
    """What the decoder of `session` was given, one entry per prediction."""
    return []


@pytest.fixture
def session(decoder_inputs):
    def decode(_, inputs):
        decoder_inputs.append(inputs)
        return np.ones((1, 1, 684, 1024), np.float32), None, None

    sam = SamSession.__new__(SamSession)
    sam.encoder = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="input_image")],
        run=lambda *_: [np.zeros((1, 256, 64, 64), np.float32)],
    )
    sam.decoder = SimpleNamespace(run=decode)
    return sam


def test_rectangle_becomes_its_two_corners():
    points, labels = get_input_points(
        [
            {"type": "point", "data": [1, 2], "label": 0},
            {"type": "rectangle", "data": [10, 20, 30, 40]},
        ]
    )

    np.testing.assert_array_equal(points, [[1, 2], [10, 20], [30, 40]])
    np.testing.assert_array_equal(labels, [0, 2, 3])


def test_apply_coords_scales_to_the_target_without_changing_the_input():
    coords = np.array([[[100, 50]]])

    scaled = apply_coords(coords, (200, 400), 800)

    np.testing.assert_allclose(scaled, [[[200, 100]]])
    np.testing.assert_array_equal(coords, [[[100, 50]]])


def test_prompt_is_scaled_from_the_photo_to_the_model_input(session, decoder_inputs):
    prompt = [{"type": "rectangle", "data": [0, 0, 2048, 1368]}]

    session.predict(Image.new("RGB", (2048, 1368)), sam_prompt=prompt)

    # The last point is the padding the exported decoder expects.
    np.testing.assert_allclose(
        decoder_inputs[0]["point_coords"], [[[0, 0], [1024, 684], [0, 0]]]
    )
    np.testing.assert_array_equal(decoder_inputs[0]["point_labels"], [[2, 3, -1]])


def test_default_prompt_is_the_center_of_the_photo(session, decoder_inputs):
    session.predict(Image.new("RGB", (2048, 1368)))

    np.testing.assert_allclose(
        decoder_inputs[0]["point_coords"], [[[512, 342], [0, 0]]]
    )


@pytest.mark.parametrize(
    "prompt",
    [
        {"type": "point"},
        ["point"],
        [{"type": 1}],
        [{"type": "point", "data": ["a", "b"], "label": 1}],
        [{"type": "point", "data": [1, 2], "label": "x"}],
    ],
)
def test_malformed_prompt_is_rejected_before_encoding(session, prompt):
    def fail(*args):
        raise AssertionError("the prompt must be checked before the slow encoder runs")

    session.encoder.run = fail

    with pytest.raises(fastjsonschema.JsonSchemaException):
        session.predict(Image.new("RGB", (8, 8)), sam_prompt=prompt)


@pytest.mark.parametrize("quant, suffix", [(False, ""), (True, ".quant")])
def test_sam_quant_selects_the_quantized_files(model_home, monkeypatch, quant, suffix):
    fetched = []
    monkeypatch.setattr(
        "rembg.download.retrieve",
        lambda url, known_hash, fname, **kwargs: fetched.append((fname, known_hash)),
    )

    SamSession.download_models(sam_quant=quant)

    names = [name for name, _ in fetched]
    assert names == [
        f"sam_vit_b_01ec64.{part}{suffix}.onnx" for part in ("encoder", "decoder")
    ]
    assert all(known_hash for _, known_hash in fetched)
