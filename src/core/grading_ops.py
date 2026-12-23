"""Grading, photo quality, familiarity check, uncertainty and heatmap."""
from __future__ import annotations

from typing import Any, Dict, Optional

import cv2
import numpy as np
import torch

from src.core.constants import GRADE_NAMES
from src.core.fundus_preprocess import square_retina, to_model_input
from src.core.image_utils import assess_fundus_plausibility
from src.core.model_registry import get_registry
from src.core.runtime_config import grading_runtime_options, quality_runtime_options


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def cumulative_to_grades(cumulative: np.ndarray) -> np.ndarray:
    """P(grade > k), k = 0..3  ->  P(grade = 0..4)."""
    c = np.minimum.accumulate(np.asarray(cumulative, dtype=np.float64))
    full = np.concatenate([[1.0], c, [0.0]])
    return full[:-1] - full[1:]


def calibrate(logits: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    """Turn raw ordinal logits into calibrated P(grade > k)."""
    cal = meta.get("calibration") or {}
    slope = np.asarray(cal.get("slope", [1.0] * 4), dtype=np.float64)
    shift = np.asarray(cal.get("shift", [0.0] * 4), dtype=np.float64)
    return np.minimum.accumulate(_sigmoid(np.asarray(logits, dtype=np.float64) * slope + shift))


def pick_grade(cumulative: np.ndarray, meta: Dict[str, Any]) -> int:
    """Number of 'above grade k' answers over their cut-offs, counted in order."""
    cuts = meta.get("grade_cutoffs") or [0.5] * 4
    grade = 0
    for p, cut in zip(cumulative, cuts):
        if p < cut:
            break
        grade += 1
    return grade


def grader_input(img_bgr: np.ndarray, role: str = "grading") -> torch.Tensor:
    reg = get_registry()
    square, _ = square_retina(img_bgr, int(reg.meta[role]["input_size"]))
    return torch.from_numpy(to_model_input(square))[None].to(reg.device)


def grade_image(img_bgr: np.ndarray, **_ignored: Any) -> Dict[str, Any]:
    reg = get_registry()
    model = reg.get("grading")
    if model is None:
        return {
            "available": False, "error": "The grading model is not installed.", "grade": None, "grade_name": None,
            "probabilities": None, "logits": None, "p_referable": None, "p_vt": None, "confidence": None,
        }
    x = grader_input(img_bgr)
    views = torch.cat([x, x.flip(-1)]) if grading_runtime_options()["tta"] == "hflip" else x
    with reg.inference_lock:
        raw = reg.run_grading_onnx(views.cpu().numpy()) if reg.use_onnx else None
        backend = reg.grading_inference_backend if raw is not None else "pytorch"
        if raw is None:
            with torch.no_grad():
                raw = model(views).float().cpu().numpy()
    logits = np.asarray(raw, dtype=np.float64).mean(axis=0)
    meta = reg.meta["grading"]
    cumulative = calibrate(logits, meta)
    grade = pick_grade(cumulative, meta)
    probs = cumulative_to_grades(cumulative)
    return {
        "available": True,
        "error": None,
        "grade": grade,
        "grade_name": GRADE_NAMES[grade],
        "probabilities": probs,
        "logits": logits,
        "p_any_dr": float(cumulative[0]),
        "p_referable": float(cumulative[1]),
        "p_vt": float(cumulative[2]),
        "confidence": float(probs[grade]),
        "inference_backend": backend,
        "tta_mode": "hflip" if len(views) == 2 else "none",
    }


def compute_quality(img_bgr: np.ndarray, image_path: Optional[str] = None) -> Dict[str, Any]:
    """Is the photo good enough to grade? Model score plus simple measurements.

    ``overall`` is 100 minus the probability that the photo is too poor to grade.
    """
    from src.quality import artifact_detection, contrast, focus, fov, illumination

    square, _ = square_retina(img_bgr, 640)
    gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)
    whole = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    measures = {
        "focus": focus.compute_focus_score(gray),
        "illumination": illumination.compute_illumination_score(gray),
        "fov": fov.compute_fov_score(whole),
        "contrast": contrast.compute_contrast_score(gray),
        "artifact_level": artifact_detection.compute_artifact_level(gray),
    }
    measures = {k: round(float(v), 1) for k, v in measures.items()}
    plausible, reason, _ = assess_fundus_plausibility(img_bgr)

    reg = get_registry()
    model = reg.get("quality")
    score = None
    if model is not None:
        with reg.inference_lock, torch.no_grad():
            score = 100.0 * (1.0 - float(torch.sigmoid(model(grader_input(img_bgr, "quality"))[0, 0])))
    overall = score if score is not None else float(np.mean([measures[k] for k in ("focus", "illumination", "fov", "contrast")]))
    if not plausible:
        overall = min(overall, 10.0)

    opts = quality_runtime_options()
    if overall < opts["borderline_threshold"]:
        status, label = "REJECT", "BAD"
    elif overall < opts["accept_threshold"]:
        status, label = "REVIEW", "BORDERLINE"
    else:
        status, label = "ACCEPT", "GOOD"
    return {
        **measures, "overall": round(float(overall), 1), "status": status, "label": label,
        "plausible_fundus": plausible, "plausibility_reason": reason,
        "model_score": None if score is None else round(score, 1), "model_available": model is not None,
    }


def grader_features(img_bgr: np.ndarray) -> np.ndarray:
    reg = get_registry()
    model = reg.get("grading")
    with reg.inference_lock, torch.no_grad():
        f = model.forward_head(model.forward_features(grader_input(img_bgr)), pre_logits=True)
    return f[0].float().cpu().numpy().astype(np.float64)


def compute_ood(img_bgr: np.ndarray) -> Dict[str, Any]:
    """How unusual is this photo compared with the training photos?

    Distance of the grader's internal features from the training set, given as
    the share of held-back normal photos that were less unusual than this one.
    """
    reg = get_registry()
    stats = reg.ood_stats
    if reg.get("grading") is None or stats is None:
        return {"available": False, "score": None, "level": "Not available", "raw_distance": None,
                "note": "Reference statistics are missing."}
    z = (grader_features(img_bgr) - stats["mean"]) @ stats["components"].T
    distance = float(np.sqrt(np.sum(z**2 / stats["variance"])))
    score = float(np.mean(stats["reference_distances"] <= distance))
    level = "HIGH" if distance > float(stats["high"]) else "MEDIUM" if distance > float(stats["medium"]) else "LOW"
    note = "Distance from the training photos, compared with photos kept out of training."
    # Every one of about 5,000 real photos checked was redder than this. Swapped or false colours are not.
    small = cv2.resize(img_bgr, (160, 160), interpolation=cv2.INTER_AREA).astype(float)
    lit = small.max(2) > 25
    if lit.any() and small[..., 2][lit].mean() < 0.9 * small[..., 0][lit].mean():
        level, note = "HIGH", "The colours are not those of a normal colour retina photo."
    return {"available": True, "score": score, "level": level, "raw_distance": distance, "note": note}


def uncertainty_from_probabilities(probs: np.ndarray) -> Dict[str, Any]:
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    entropy = float(-np.sum(probs * np.log(probs)))
    normalised = float(entropy / np.log(len(probs)))
    level = "LOW" if normalised < 0.5 else "MEDIUM" if normalised < 0.75 else "HIGH"
    return {"entropy": entropy, "normalized_entropy": normalised, "confidence": float(np.max(probs)),
            "uncertainty_level": level, "method": "predictive_entropy"}


def uncertainty_mc_dropout(img_bgr: np.ndarray, num_samples: int = 20) -> Dict[str, Any]:
    """Repeat the last layer with random dropout and report how much the answer moves."""
    reg = get_registry()
    model = reg.get("grading")
    if model is None:
        return {"available": False, "note": "The grading model is not installed."}
    rate = float(reg.meta["grading"].get("drop_rate") or 0.0)
    feats = torch.from_numpy(grader_features(img_bgr)).float().to(reg.device)
    with reg.inference_lock, torch.no_grad():
        drop = torch.nn.functional.dropout(feats.repeat(num_samples, 1), rate, training=True)
        logits = model.get_classifier()(drop).float().cpu().numpy()
    cumulative = np.stack([calibrate(z, reg.meta["grading"]) for z in logits])
    referable = cumulative[:, 1]
    mean = np.mean([cumulative_to_grades(c) for c in cumulative], axis=0)
    return {
        "available": True, "method": "mc_dropout", "num_samples": num_samples, "mean_probabilities": mean,
        "p_referable_mean": float(referable.mean()), "p_referable_std": float(referable.std()),
        "variance": float(cumulative.var(axis=0).mean()),
        "uncertainty_level": uncertainty_from_probabilities(mean)["uncertainty_level"],
    }


def compute_gradcam(img_bgr: np.ndarray, grade: Optional[int] = None) -> Dict[str, Any]:
    """Grad-CAM from the real grading network, drawn on the square retina picture.

    It explains the question that decided the grade: "is it at least grade g?"
    (or "is there any DR?" when the grade is 0).
    """
    reg = get_registry()
    model = reg.get("grading")
    if model is None:
        return {"available": False, "heatmap": None, "overlay": None, "note": "The grading model is not installed."}
    question = max(int(grade or 0) - 1, 0)
    with reg.inference_lock, torch.enable_grad():
        model.zero_grad(set_to_none=True)
        maps = model.forward_features(grader_input(img_bgr))
        maps.retain_grad()
        model.forward_head(maps)[0, question].backward()
        cam = torch.relu((maps.grad.mean((2, 3), keepdim=True) * maps).sum(1))[0].detach().float().cpu().numpy()
        model.zero_grad(set_to_none=True)
    size = 900
    square, _ = square_retina(img_bgr, size)
    peak = float(cam.max())
    heat = cv2.resize(cam / peak if peak > 0 else cam, (size, size), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    alpha = (0.65 * heat)[..., None]
    overlay = (square * (1 - alpha) + color * alpha).astype(np.uint8)
    text = "any sign of DR" if question == 0 else f"grade {question + 1} or worse"
    return {
        "available": peak > 0, "heatmap": heat, "overlay": overlay, "target_class": question + 1,
        "method": "Grad-CAM on the last feature layer of the grading network",
        "note": f"Shows where the grading model looked when deciding on {text}. It is coarse and is not a lesion map.",
    }
