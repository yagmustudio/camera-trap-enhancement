"""Smoke tests of app.py with Streamlit's AppTest.

AppTest cannot simulate a file upload, so the app is driven through its
"Sample image" option, with the sample folders pointed at generated images.
"""
import cv2
import pytest
from streamlit.testing.v1 import AppTest

from scripts.make_sample import make_night_scene, make_night_scene_color
from src import ui_helpers as helpers

TIMEOUT = 60


@pytest.fixture
def samples(tmp_path, monkeypatch):
    folder = tmp_path / "samples"
    folder.mkdir()
    cv2.imwrite(str(folder / "color.png"), make_night_scene_color())
    cv2.imwrite(str(folder / "gray.png"), make_night_scene())
    monkeypatch.setattr(helpers, "SAMPLE_DIRS", (folder,))
    return folder


def sample_app(sample="samples/color.png"):
    at = AppTest.from_file("app.py", default_timeout=TIMEOUT).run()
    at.sidebar.radio(key="source").set_value("Sample image").run()
    at.sidebar.selectbox(key="sample").set_value(sample).run()
    return at


def expected_metrics(folder, name, method, params, denoise_method="none", denoise_params=None):
    img = helpers.decode_image((folder / name).read_bytes())
    enhanced = helpers.run_pipeline(img, method, params, denoise_method, denoise_params)
    return helpers.image_metrics(enhanced)


def shown_metrics(at):
    return {m.label: m.value for m in at.metric}


def assert_metrics_shown(at, metrics):
    assert shown_metrics(at) == {"Brightness": f"{metrics['mean']:.1f}",
                                 "Contrast": f"{metrics['std']:.1f}",
                                 "Entropy": f"{metrics['entropy']:.2f}"}


def test_without_an_image_the_app_asks_for_one(samples):
    at = AppTest.from_file("app.py", default_timeout=TIMEOUT).run()
    assert not at.exception
    assert "Upload an image" in at.info[0].value
    assert at.sidebar.radio(key="method").value == "he"
    assert at.sidebar.selectbox(key="denoise").value == "none"
    assert not at.metric


def test_sample_image_is_enhanced_and_measured(samples):
    at = sample_app()
    assert not at.exception and not at.error
    assert "color.png** · 640 × 480 px · 3 channels · Global HE" in at.markdown[0].value
    assert [s.value for s in at.subheader][:2] == ["Original Image", "Enhanced Image"]
    assert_metrics_shown(at, expected_metrics(samples, "color.png", "he", {}))
    original = helpers.image_metrics(helpers.decode_image((samples / "color.png").read_bytes()))
    assert [c.value for c in at.caption if c.value.startswith("Original:")] == [
        f"Original: {original['mean']:.1f}", f"Original: {original['std']:.1f}",
        f"Original: {original['entropy']:.2f}"]


@pytest.mark.parametrize("method", ["he", "clahe", "gamma"])
@pytest.mark.parametrize("denoise_method", ["none", "gaussian", "median", "bilateral"])
def test_every_method_and_filter_runs(samples, method, denoise_method):
    at = sample_app()
    at.sidebar.radio(key="method").set_value(method).run()
    at.sidebar.selectbox(key="denoise").set_value(denoise_method).run()
    assert not at.exception and not at.error
    params = {"he": {}, "clahe": {"clip_limit": 2.0, "tile_grid": (8, 8)}, "gamma": {"gamma": 0.5}}[method]
    filter_params = helpers.DENOISE_DEFAULTS.get(denoise_method, {})
    assert_metrics_shown(at, expected_metrics(samples, "color.png", method, params,
                                              denoise_method, filter_params))


def test_parameters_change_the_result(samples):
    at = sample_app()
    at.sidebar.radio(key="method").set_value("clahe").run()
    default = shown_metrics(at)
    at.sidebar.slider(key="clip_limit").set_value(6.0).run()
    at.sidebar.slider(key="tiles_x").set_value(3).run()
    at.sidebar.slider(key="tiles_y").set_value(2).run()
    assert not at.exception
    assert shown_metrics(at) != default
    assert_metrics_shown(at, expected_metrics(samples, "color.png", "clahe",
                                              {"clip_limit": 6.0, "tile_grid": (3, 2)}))

    at.sidebar.radio(key="method").set_value("gamma").run()
    at.sidebar.slider(key="gamma").set_value(1.5).run()
    at.sidebar.selectbox(key="denoise").set_value("median").run()
    at.sidebar.slider(key="m_ksize").set_value(7).run()
    assert not at.exception
    assert_metrics_shown(at, expected_metrics(samples, "color.png", "gamma", {"gamma": 1.5},
                                              "median", {"ksize": 7}))


def test_grayscale_sample_and_switching_images(samples):
    at = sample_app("samples/gray.png")
    assert not at.exception
    assert_metrics_shown(at, expected_metrics(samples, "gray.png", "he", {}))
    at.sidebar.selectbox(key="sample").set_value("samples/color.png").run()
    assert_metrics_shown(at, expected_metrics(samples, "color.png", "he", {}))


def test_unreadable_sample_shows_an_error(samples):
    (samples / "broken.jpg").write_text("this is not a JPEG")
    at = sample_app("samples/broken.jpg")
    assert not at.exception
    assert "Could not read **broken.jpg**" in at.error[0].value
    assert not at.metric


def test_dataset_images_show_the_credit_line(samples):
    cv2.imwrite(str(samples / "5995af6f-23d2-11e8-a6a3-ec086b02610b.jpg"), make_night_scene())
    at = sample_app("samples/5995af6f-23d2-11e8-a6a3-ec086b02610b.jpg")
    assert any("rights holder Erin Boydston" in c.value and "CDLA-Permissive-1.0" in c.value for c in at.caption)
    at.sidebar.selectbox(key="sample").set_value("samples/color.png").run()
    assert not any("CDLA" in c.value for c in at.caption)


def test_no_sample_images_shows_a_warning(samples, monkeypatch, tmp_path):
    monkeypatch.setattr(helpers, "SAMPLE_DIRS", (tmp_path / "empty",))
    at = AppTest.from_file("app.py", default_timeout=TIMEOUT).run()
    at.sidebar.radio(key="source").set_value("Sample image").run()
    assert not at.exception
    assert "No sample images found" in at.warning[0].value
