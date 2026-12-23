"""Try one feature at a time from the command line.

    python scripts/demo.py list
    python scripts/demo.py all --image samples/grade_2/moderate_npdr_001.png
    python scripts/demo.py quality lesions --image my_photo.jpg

Pictures are saved in outputs/demo/.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

OUT = ROOT / "outputs/demo"
FEATURES = {}


def feature(fn):
    FEATURES[fn.__name__] = fn
    return fn


def show(**values):
    for k, v in values.items():
        print(f"  {k}: {json.dumps(v, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))}")


def save(name, img):
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / f"{name}.jpg"), img)
    print(f"  picture: outputs/demo/{name}.jpg")


def saved_result(name):
    path = ROOT / f"outputs/evaluation/{name}.json"
    if not path.exists():
        raise RuntimeError(f"{path.name} is missing. Run: python scripts/evaluate/run_all.py")
    return json.loads(path.read_text())


@feature
def quality(img, path):
    """Is the photo good enough? Advice for a better one."""
    from src.core.grading_ops import compute_quality
    from src.quality.recapture_instructions import recapture_advice

    q = compute_quality(img)
    show(score=q["overall"], label=q["label"], measures={k: q[k] for k in ("focus", "illumination", "fov", "contrast")})
    blurred = cv2.GaussianBlur(img, (0, 0), max(img.shape) / 60)
    b = compute_quality(blurred)
    show(score_if_blurred=b["overall"], label_if_blurred=b["label"], advice_if_blurred=recapture_advice(b))


@feature
def enhancement(img, path):
    """Clearer view of the photo, and a check that it adds or hides no lesion marks."""
    from src.enhancement.enhance import check_enhancement

    r = check_enhancement(img)
    save("enhanced", r.pop("enhanced"))
    show(**r)


@feature
def grading(img, path):
    """Grade 0 to 4 with calibrated chances."""
    from src.core.grading_ops import grade_image

    g = grade_image(img)
    show(grade=g["grade"], name=g["grade_name"], chance_of_each_grade=np.round(g["probabilities"], 3), p_referable=round(g["p_referable"], 4))


@feature
def uncertainty(img, path):
    """How sure is the model, by entropy and by repeated dropout?"""
    from src.core.grading_ops import grade_image, uncertainty_from_probabilities, uncertainty_mc_dropout

    show(entropy=uncertainty_from_probabilities(grade_image(img)["probabilities"]), dropout=uncertainty_mc_dropout(img))


@feature
def unusual_photo(img, path):
    """Does the photo look like the training photos? Compared with random noise colours."""
    from src.core.grading_ops import compute_ood

    odd = cv2.applyColorMap(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_JET)
    show(this_photo=compute_ood(img), same_photo_in_false_colours=compute_ood(odd))


@feature
def lesions(img, path):
    """Mark microaneurysms, haemorrhages, hard exudates and cotton wool spots."""
    from src.core.fundus_preprocess import square_retina
    from src.core.pipeline import DISPLAY, draw_lesions
    from src.core.segmentation_ops import LESION_KEYS, analyse_retina

    r = analyse_retina(img)
    show(**{k: r["lesions"][k]["total"] for k in LESION_KEYS}, haemorrhages_by_quadrant=r["hemorrhage_quadrants"])
    save("lesions", draw_lesions(square_retina(img, DISPLAY)[0], r))


@feature
def anatomy(img, path):
    """Vessels, optic disc, centre of vision, and exudates near it."""
    from src.core.fundus_preprocess import square_retina
    from src.core.pipeline import DISPLAY, draw_anatomy
    from src.core.segmentation_ops import analyse_retina

    r = analyse_retina(img)
    show(vessel_share_of_retina=round(r["vessel_density"], 3), landmarks=r["landmarks"], disc_diameter=r["disc_diameter"], macula=r["macula"])
    save("anatomy", draw_anatomy(square_retina(img, DISPLAY)[0], r))


@feature
def heatmap(img, path):
    """Where the grading model looked (Grad-CAM)."""
    from src.core.grading_ops import compute_gradcam, grade_image

    h = compute_gradcam(img, grade_image(img)["grade"])
    show(method=h["method"], note=h["note"])
    save("heatmap", h["overlay"])


@feature
def what_if(img, path):
    """Paint out each lesion type and grade again."""
    from src.explain.counterfactual import counterfactual

    show(**counterfactual(img))


@feature
def decision(img, path):
    """The full pipeline and the final decision."""
    from src.core.pipeline import run_screening

    r = run_screening(img_bgr=img, include_gradcam=False)
    show(decision=r["decision"], reason=r["decision_reason"], urgency=r["urgency"], timing=r["timing"], flags=r["flags"])


@feature
def report(img, path):
    """Two-page PDF report."""
    from src.core.pipeline import run_screening
    from src.report.pdf_report import generate_pdf_report

    OUT.mkdir(parents=True, exist_ok=True)
    print("  file:", generate_pdf_report(run_screening(img_bgr=img, patient={"patient_id": "DEMO-1", "laterality": "OD"}), str(OUT / "report.pdf")))


@feature
def privacy(img, path):
    """Remove hidden data from a photo file and encrypt patient text."""
    from cryptography.fernet import Fernet
    from PIL import Image

    from src.privacy.image_privacy import hidden_data, strip_hidden_data

    with tempfile.TemporaryDirectory() as tmp:
        exif = Image.Exif()
        exif[0x010F], exif[0x013B] = "Demo camera", "Demo name"
        src = Path(tmp) / "with_exif.jpg"
        Image.fromarray(img[..., ::-1]).save(src, exif=exif)
        clean = strip_hidden_data(src, Path(tmp) / "clean.png")
        show(before=hidden_data(src.read_bytes()), after=hidden_data(clean.read_bytes()))
    key = Fernet(Fernet.generate_key())
    token = key.encrypt(b"demo note")
    show(encrypted_text=token.decode()[:32] + "...", reads_back=key.decrypt(token).decode())


@feature
def review(img, path):
    """Save a clinician's correction and count agreement (in a temporary database)."""
    from src.db.screening_db import ScreeningDB

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db = ScreeningDB(Path(tmp) / "demo.db")
        for i, (model, person) in enumerate(((2, 2), (1, 2), (0, 0))):
            db.save_review(f"DEMO-{i}", "agree" if model == person else "change", model, person, "Demo reviewer", None)
        show(**db.review_stats())


@feature
def dashboard(img, path):
    """Totals from the screenings saved on this computer."""
    from src.db.screening_db import ScreeningDB

    show(**ScreeningDB().stats())


@feature
def old_against_new(img, path):
    """Old and new grader on the same test photos."""
    for label, name in (("old", "old_metrics"), ("new", "test_metrics")):
        r = saved_result(name)
        show(**{label: {k: round(r[k]["point"], 3) for k in ("quadratic_kappa", "sensitivity", "specificity", "referable_auc")}})


@feature
def ablation(img, path):
    """What each part adds."""
    r = saved_result("ablation")
    show(variants=r["variants"], gain=r["auc_gain_from_lesion_counts"])


@feature
def subgroups(img, path):
    """Results by photo size. Groups of people could not be tested."""
    r = saved_result("ablation")
    show(by_photo_size={k: v["sensitivity"] for k, v in r["by_photo_size"].items()}, note=r["subgroup_note"])


@feature
def small_computers(img, path):
    """Size and speed of the ONNX and 8-bit versions."""
    show(**saved_result("edge")["versions"])


@feature
def planning(img, path):
    """Rough clinic numbers for a screening programme."""
    from dataclasses import replace

    from src.planning.clinic_model import Assumptions, cheapest, measured_share_needing_a_person, plan

    a = replace(Assumptions(), share_needing_a_person=measured_share_needing_a_person())
    show(share_needing_a_person=a.share_needing_a_person, ten_clinics=plan(a, 50000), cheapest_for_100000=cheapest(100000, a))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("feature", nargs="+", help="feature names, 'all' or 'list'")
    ap.add_argument("--image", default=str(ROOT / "samples/grade_2/moderate_npdr_001.png"))
    a = ap.parse_args()
    if a.feature == ["list"]:
        for name, fn in FEATURES.items():
            print(f"{name:18s} {fn.__doc__}")
        return
    img = cv2.imread(a.image)
    if img is None:
        raise SystemExit(f"Cannot read {a.image}")
    names = list(FEATURES) if a.feature == ["all"] else a.feature
    failed = []
    for name in names:
        print(f"\n{name}: {FEATURES[name].__doc__}")
        try:
            FEATURES[name](img, a.image)
        except Exception as exc:
            failed.append(name)
            print("  FAILED:", exc)
            if not isinstance(exc, RuntimeError):
                traceback.print_exc()
    print(f"\n{len(names) - len(failed)} of {len(names)} worked." + (f" Failed: {', '.join(failed)}" if failed else ""))
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
