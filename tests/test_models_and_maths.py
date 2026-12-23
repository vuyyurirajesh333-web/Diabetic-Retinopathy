"""Preprocessing, probability maths, model files and settings."""
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from src.core.fundus_preprocess import square_retina, to_model_input
from src.core.grading_ops import calibrate, cumulative_to_grades, pick_grade, uncertainty_from_probabilities
from src.core.runtime_config import grading_runtime_options, quality_runtime_options, triage_runtime_options
from src.models.packages import build_network, load_package, save_package

ROOT = Path(__file__).resolve().parents[1]


def disc_photo(w=900, h=600, r=260, centre=None):
    img = np.zeros((h, w, 3), np.uint8)
    cv2.circle(img, centre or (w // 2, h // 2), r, (40, 90, 180), -1)
    return img


def test_crop_is_square_and_ignores_black_border():
    a, _ = square_retina(disc_photo(), 256)
    b, _ = square_retina(disc_photo(1200, 800, 260, (400, 300)), 256)
    assert a.shape == b.shape == (256, 256, 3)
    assert np.abs(a.astype(int) - b.astype(int)).mean() < 4


def test_cumulative_probabilities_become_grades():
    p = cumulative_to_grades([0.9, 0.7, 0.2, 0.05])
    assert p.sum() == pytest.approx(1) and np.allclose(p, [0.1, 0.2, 0.5, 0.15, 0.05])
    assert (cumulative_to_grades([0.2, 0.6, 0.1, 0.3]) >= 0).all()


def test_calibration_and_grade_choice():
    meta = {"calibration": {"slope": [1, 1, 1, 1], "shift": [0, 0, 0, 0]}}
    c = calibrate(np.array([5.0, 2.0, -1.0, -4.0]), meta)
    assert (np.diff(c) <= 0).all() and pick_grade(c, meta) == 2
    assert pick_grade(calibrate(np.array([5.0, 2.0, -1.0, -4.0]), {"calibration": {"slope": [1] * 4, "shift": [0, 0, 3, 0]}}), {}) == 3


def test_uncertainty_levels():
    assert uncertainty_from_probabilities([0.98, 0.005, 0.005, 0.005, 0.005])["uncertainty_level"] == "LOW"
    assert uncertainty_from_probabilities([0.2] * 5)["uncertainty_level"] == "HIGH"


def test_model_package_round_trip(tmp_path):
    meta = {"kind": "ordinal_grader", "arch": "resnet18", "input_size": 64, "drop_rate": 0.0, "outputs": 4}
    net = build_network(meta).eval()
    save_package("tiny", net, meta, tmp_path)
    again, loaded = load_package("tiny", torch.device("cpu"), tmp_path)
    x = torch.from_numpy(to_model_input(square_retina(disc_photo(), 64)[0]))[None]
    with torch.no_grad():
        assert torch.allclose(net(x), again(x), atol=1e-6) and again(x).shape == (1, 4)
    assert loaded == meta


def test_settings_defaults_and_overrides():
    assert grading_runtime_options({})["grader_package"] == "dr_grader"
    assert grading_runtime_options({"grading": {"tta": "none", "grader_package": "x"}}) == {"grader_package": "x", "use_onnx": False, "tta": "none"}
    assert quality_runtime_options({"quality": {"accept_threshold": 70}})["accept_threshold"] == 70
    assert triage_runtime_options({})["referable_probability_threshold"] is None
    assert triage_runtime_options({"triage": {"referable_probability_threshold": 0.3}})["referable_probability_threshold"] == 0.3


def test_no_photo_or_copy_is_shared_between_training_and_test():
    """Guards against the leak found in the old project."""
    path = ROOT / "data/processed/aptos_splits.csv"
    if not path.exists():
        pytest.skip("split file not on this computer")
    import pandas as pd

    df = pd.read_csv(path)
    used = df[df.split.isin(["train", "val", "test"])]
    assert used.id_code.is_unique
    assert (used.groupby("group").split.nunique() == 1).all()


def test_enhancement_brightens_dark_photos_and_leaves_shape():
    from src.enhancement.enhance import enhance_image, red_free

    dark = (disc_photo() * 0.4).astype(np.uint8)
    assert enhance_image(dark).mean() > dark.mean()
    assert red_free(dark).shape == dark.shape


def test_hidden_photo_data_is_removed(tmp_path):
    from PIL import Image

    from src.privacy.image_privacy import hidden_data, strip_hidden_data

    exif = Image.Exif()
    exif[0x013B] = "Someone"
    Image.new("RGB", (80, 80), "red").save(tmp_path / "a.jpg", exif=exif)
    assert hidden_data((tmp_path / "a.jpg").read_bytes())["Artist"] == "Someone"
    assert hidden_data(strip_hidden_data(tmp_path / "a.jpg", tmp_path / "b.png").read_bytes()) == {}


def test_clinic_plan_counts_only_photos_that_need_a_person():
    from src.planning.clinic_model import Assumptions, cheapest, plan

    p = plan(Assumptions(), 50000)
    assert p["doctors"] < p["doctors_without_tool"] and p["patients_not_reached"] == 0
    assert cheapest(100000)["capacity_per_year"] >= 100000
