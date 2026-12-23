"""Runs the real trained models. Slower, and skipped when a model is not installed.

    python -m pytest tests_models -q
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pytest

from src.core.model_registry import get_registry
from src.core.pipeline import run_screening

PHOTOS = sorted((ROOT / "samples/held_out").glob("*.jpg"))
needs = lambda role: pytest.mark.skipif(not get_registry().available(role), reason=f"{role} model is not installed")


@pytest.fixture(scope="module")
def results():
    return {p.name: run_screening(img_bgr=cv2.imread(str(p))) for p in PHOTOS}


@needs("grading")
def test_every_sample_gets_a_full_result(results):
    assert len(results) == 10
    for r in results.values():
        assert r["decision"] and r["timing"]
        if r["grading"]["available"]:
            assert sum(r["grading"]["probabilities"]) == pytest.approx(1, abs=1e-6)


@needs("grading")
def test_severe_samples_are_never_sent_home(results):
    for name, r in results.items():
        if name[6] in "34":
            assert r["decision"] != "ROUTINE FOLLOW-UP", name


@needs("grading")
def test_same_photo_gives_same_answer_and_photos_differ(results):
    again = run_screening(img_bgr=cv2.imread(str(PHOTOS[-1])))
    assert np.allclose(again["grading"]["logits"], results[PHOTOS[-1].name]["grading"]["logits"], atol=1e-3)
    assert len({round(float(r["grading"]["p_referable"] or 0), 4) for r in results.values()}) > 5


@needs("grading")
def test_heatmap_depends_on_the_network():
    """Sanity check: after the last block is scrambled the heatmap must change."""
    import copy

    import torch

    from src.core.grading_ops import compute_gradcam

    reg, img = get_registry(), cv2.imread(str(PHOTOS[-1]))
    before, keep = compute_gradcam(img, 3)["heatmap"], reg._models["grading"]
    try:
        net = copy.deepcopy(keep)
        last = net.layer4 if hasattr(net, "layer4") else net.blocks[-1]
        for p in last.parameters():
            torch.nn.init.normal_(p, std=0.02)
        reg._models["grading"] = net
        after = compute_gradcam(img, 3)["heatmap"]
    finally:
        reg._models["grading"] = keep
    assert before.std() > 0.05
    # A completely flat map after scrambling also counts as changed.
    assert after.std() < 1e-6 or abs(np.corrcoef(before.ravel(), after.ravel())[0, 1]) < 0.7


@needs("grading")
def test_swapped_colours_are_noticed(results):
    from src.core.grading_ops import compute_ood

    assert compute_ood(cv2.imread(str(PHOTOS[0]))[..., ::-1].copy())["level"] == "HIGH"
    assert all(r["ood"]["level"] != "HIGH" for name, r in results.items() if name[6] in "012")


@needs("vessel")
def test_vessel_model_outlines_vessels_not_the_whole_retina(results):
    """The old model marked 69% of the retina as vessel; the true share is about 9 to 15%."""
    assert 0.02 < np.median([r["anatomy"]["vessel_density"] for r in results.values() if r["anatomy"]["vessel_density"]]) < 0.25


@needs("lesions")
def test_healthy_samples_are_not_sent_to_a_specialist_for_the_macula(results):
    for name, r in results.items():
        if name.startswith("grade_0"):
            assert not r["macula"]["exudates_near_fovea"], name


@needs("quality")
@pytest.mark.parametrize("name", ["blank_black.jpg", "noise_random.jpg"])
def test_non_retina_pictures_are_not_graded(name):
    files = {p.name: p for p in (ROOT / "samples/invalid").glob("*.jpg")}
    img = cv2.imread(str(files[name])) if name in files else np.zeros((400, 400, 3), np.uint8)
    r = run_screening(img_bgr=img)
    assert r["decision"] == "RECAPTURE" and r["grading"]["grade"] is None
