"""Streamlit user interface for camera trap image enhancement.

Run from the repository root:
    streamlit run app.py

This file only holds widgets and layout. Decoding, the denoise → enhance
pipeline, metrics, histograms and PNG encoding come from src/ui_helpers.py,
which calls the existing functions in src/enhancement.py and src/metrics.py.
"""
import hashlib
from typing import Any, Dict, Optional, Tuple

import numpy as np
import streamlit as st

import src.ui_helpers as helpers

METRIC_HELP = {
    "mean": "Average gray level of the image: 0 = black, 255 = white.",
    "std": "How far apart the dark and bright parts are (standard deviation of the gray levels).",
    "entropy": "How many different gray levels the image uses, in bits (0 to 8).",
}
METHOD_HELP = {
    "he": "Stretches the brightness of the whole photo from black to white.",
    "clahe": "Does the same in small patches, with a limit so it never overdoes it.",
    "gamma": "Lifts the dark tones and leaves the bright ones almost unchanged.",
}


@st.cache_data(max_entries=8, show_spinner=False)
def decode_cached(data: bytes) -> np.ndarray:
    return helpers.decode_image(data)


@st.cache_data(max_entries=32, show_spinner="Enhancing…")
def enhance_cached(digest: str, _img: np.ndarray, method: str, params: Tuple[Tuple[str, Any], ...],
                   denoise_method: str, denoise_params: Tuple[Tuple[str, Any], ...]) -> np.ndarray:
    """Cached by the image digest and the settings (``_img`` itself is not hashed)."""
    return helpers.run_pipeline(_img, method, dict(params), denoise_method, dict(denoise_params))


def choose_source() -> Optional[Tuple[str, bytes]]:
    """Sidebar image source; returns (file name, bytes), or None if nothing chosen."""
    st.sidebar.header("1 · Image")
    samples = helpers.list_sample_images()
    source = st.sidebar.radio("Source", ["Upload", "Sample image"], key="source", horizontal=True)
    if source == "Upload":
        uploaded = st.sidebar.file_uploader("JPG, JPEG or PNG", type=["jpg", "jpeg", "png"], key="upload")
        if uploaded is None:
            st.info("Upload an image in the sidebar, or choose **Sample image**.")
            return None
        return uploaded.name, uploaded.getvalue()
    if not samples:
        st.warning("No sample images found. Run `python scripts/make_sample.py` or "
                   "`python scripts/download_dataset.py`, or upload an image.")
        return None
    names = [f"{path.parent.name}/{path.name}" for path in samples]
    coyote = "night/5995af6f-23d2-11e8-a6a3-ec086b02610b.jpg"
    choice = st.sidebar.selectbox("Sample", names, index=names.index(coyote) if coyote in names else 0,
                                  key="sample")
    path = samples[names.index(choice)]
    return path.name, path.read_bytes()


def choose_method() -> Tuple[str, Dict[str, Any]]:
    st.sidebar.header("2 · Enhancement")
    method = st.sidebar.radio("Method", helpers.METHODS, format_func=helpers.METHOD_LABELS.get, key="method")
    st.sidebar.caption(METHOD_HELP[method])
    if method == "clahe":
        clip_limit = st.sidebar.slider("Clip limit (strength cap)", 0.1, 10.0,
                                       float(helpers.DEFAULTS["clip_limit"]), 0.1, key="clip_limit")
        cols, rows = helpers.DEFAULTS["tile_grid"]
        tiles_x = st.sidebar.slider("Patches across", 1, 32, int(cols), 1, key="tiles_x")
        tiles_y = st.sidebar.slider("Patches down", 1, 32, int(rows), 1, key="tiles_y")
        return method, {"clip_limit": float(clip_limit), "tile_grid": (int(tiles_x), int(tiles_y))}
    if method == "gamma":
        gamma = st.sidebar.slider("Gamma (below 1 brightens)", 0.1, 3.0,
                                  float(helpers.DEFAULTS["gamma"]), 0.05, key="gamma")
        return method, {"gamma": float(gamma)}
    return method, {}


def choose_denoise() -> Tuple[str, Dict[str, Any]]:
    st.sidebar.header("3 · Noise filter")
    method = st.sidebar.selectbox("Applied before enhancement", helpers.DENOISE_METHODS,
                                  format_func=helpers.DENOISE_LABELS.get, key="denoise")
    defaults = helpers.DENOISE_DEFAULTS.get(method, {})
    if method == "gaussian":
        ksize = st.sidebar.slider("Kernel size (odd)", 1, 31, int(defaults["ksize"]), 2, key="g_ksize")
        sigma = st.sidebar.slider("Sigma (0 = from kernel size)", 0.0, 10.0, float(defaults["sigma"]), 0.1,
                                  key="g_sigma")
        return method, {"ksize": int(ksize), "sigma": float(sigma)}
    if method == "median":
        ksize = st.sidebar.slider("Kernel size (odd)", 3, 31, int(defaults["ksize"]), 2, key="m_ksize")
        return method, {"ksize": int(ksize)}
    if method == "bilateral":
        d = st.sidebar.slider("Neighbourhood diameter", 1, 15, int(defaults["d"]), 1, key="b_d")
        sigma_color = st.sidebar.slider("Sigma color", 1.0, 200.0, float(defaults["sigma_color"]), 1.0,
                                        key="b_sigma_color")
        sigma_space = st.sidebar.slider("Sigma space", 1.0, 200.0, float(defaults["sigma_space"]), 1.0,
                                        key="b_sigma_space")
        return method, {"d": int(d), "sigma_color": float(sigma_color), "sigma_space": float(sigma_space)}
    return method, {}


def show_metrics(original: np.ndarray, enhanced: np.ndarray) -> None:
    before, after = helpers.image_metrics(original), helpers.image_metrics(enhanced)
    changes = helpers.metric_changes(before, after)
    columns = st.columns(3)
    for column, key in zip(columns, ("mean", "std", "entropy")):
        digits = 2 if key == "entropy" else 1
        with column:
            st.metric(helpers.METRIC_LABELS[key], f"{after[key]:.{digits}f}", f"{changes[key]:+.{digits}f}",
                      delta_color="off", help=METRIC_HELP[key], border=True)
            st.caption(f"Original: {before[key]:.{digits}f}")


def main() -> None:
    st.set_page_config(page_title="Camera Trap Image Enhancement", layout="wide")
    st.title("Camera Trap Image Enhancement")
    st.caption("Make dark night photos from camera traps visible: global histogram equalization (HE), "
               "CLAHE or gamma correction, with an optional noise filter first. "
               "Only the brightness is changed; colors stay.")

    selection = choose_source()
    method, params = choose_method()
    denoise_method, denoise_params = choose_denoise()
    if selection is None:
        st.stop()
    name, data = selection

    try:
        original = decode_cached(data)
    except (ValueError, TypeError) as exc:
        st.error(f"Could not read **{name}**: {exc}")
        st.stop()
    try:
        enhanced = enhance_cached(hashlib.sha1(data).hexdigest(), original, method,
                                  tuple(sorted(params.items())), denoise_method,
                                  tuple(sorted(denoise_params.items())))
        png = helpers.encode_png(enhanced)
    except (ValueError, TypeError) as exc:
        st.error(f"Processing failed: {exc}")
        st.stop()

    width, height, channels = helpers.image_info(original)
    filter_text = "" if denoise_method == "none" else f"{helpers.DENOISE_LABELS[denoise_method]} filter → "
    st.markdown(f"**{name}** · {width} × {height} px · {channels} channels · "
                f"{filter_text}{helpers.METHOD_LABELS[method]}")

    left, right = st.columns(2, gap="medium")
    with left:
        st.subheader("Original Image")
        st.image(original, channels="BGR", width="stretch")
    with right:
        st.subheader("Enhanced Image")
        st.image(enhanced, channels="BGR", width="stretch")
    credit = helpers.dataset_credit(name)
    if credit:
        st.caption(credit)

    st.subheader("Analysis (luminance channel)")
    show_metrics(original, enhanced)
    st.pyplot(helpers.histogram_figure(original, enhanced, method), width="stretch")

    st.download_button("Download enhanced image (PNG)", png, file_name=helpers.output_filename(name, method),
                       mime="image/png", on_click="ignore", type="primary", key="download")


main()
