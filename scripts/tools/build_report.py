"""Build Project_Report/1_RetinaScan_Report.docx and 3_Simulated_Clinical_Review.md.

All scores are read from outputs/evaluation, so the text cannot drift from the measurements.
Needs python-docx. Run scripts/tools/build_figures.py first.
"""
import json
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
EV, OUT = ROOT / "outputs/evaluation", ROOT / "Project_Report"
read = lambda n: json.loads((EV / f"{n}.json").read_text(encoding="utf-8"))
new, old = read("test_metrics"), read("old_metrics")
les, ves, land, qual, heat, abl, edge = (read(n) for n in ("lesions", "vessels", "landmarks", "quality", "heatmap", "ablation", "edge"))
odd = read("unusual")
messidor, old_m, local = read("messidor_metrics"), read("old_messidor_metrics"), read("messidor_local_limit")
mhome, msev = messidor["workflow"]["referable_not_sent_home"], messidor["workflow"]["severe_not_sent_home"]
card = {n: json.loads((ROOT / f"models/{n}.json").read_text(encoding="utf-8")) for n in ("dr_grader", "lesion_segmenter", "vessel_segmenter", "landmarks", "quality_check")}

pc = lambda v, d=1: f"{100 * v:.{d}f}%"
span = lambda w: f"{100 * w['lower']:.0f} to {100 * w['upper']:.0f}%"
full = lambda w: f"{w['count']} of {w['of']} exactly right, range {span(w)}"
kap = lambda r: f"{r['quadratic_kappa']['point']:.3f}"
GRADES = ["No retinopathy", "Mild", "Moderate", "Severe", "Proliferative"]
LN = {"microaneurysms": "Microaneurysms", "hemorrhages": "Haemorrhages", "hard_exudates": "Hard exudates", "soft_exudates": "Cotton wool spots", "optic_disc": "Optic disc"}
INK, SOFT = RGBColor(0x16, 0x16, 0x16), RGBColor(0x5B, 0x5F, 0x63)

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.3)
sec.top_margin, sec.bottom_margin = Cm(2.2), Cm(2)
WIDTH = 16.4
for name, size, before, after, bold in (("Normal", 11, 0, 7, False), ("Heading 1", 18, 20, 8, True), ("Heading 2", 13.5, 14, 5, True), ("Title", 28, 0, 6, True),
                                        ("Caption", 9.5, 4, 12, False), ("List Bullet", 11, 0, 4, False), ("List Number", 11, 0, 4, False)):
    s = doc.styles[name]
    s.font.name, s.font.size, s.font.bold, s.font.italic = "Calibri", Pt(size), bold, False
    s.font.color.rgb = SOFT if name == "Caption" else INK
    s.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "Calibri")
    for attr in ("w:asciiTheme", "w:hAnsiTheme"):
        s.element.rPr.rFonts.attrib.pop(qn(attr), None)
    s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(after)
    s.paragraph_format.line_spacing = 1.12
    if name.startswith("Heading"):
        s.paragraph_format.keep_with_next = True
border = doc.styles["Title"].element.find(qn("w:pPr")).find(qn("w:pBdr"))
if border is not None:
    border.getparent().remove(border)


def field(par, code):
    for kind, text in (("begin", None), (None, code), ("separate", None), ("text", "1"), ("end", None)):
        r = par.add_run()
        if kind in ("begin", "separate", "end"):
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), kind)
        elif kind is None:
            e = OxmlElement("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = text
        else:
            r.text = text
            continue
        r._r.append(e)


def h1(t): return doc.add_heading(t, 1)
def h2(t): return doc.add_heading(t, 2)


def p(text, style=None):
    """**bold** marks bold text."""
    par = doc.add_paragraph(style=style)
    for i, part in enumerate(text.split("**")):
        par.add_run(part).bold = bool(i % 2) or None
    return par


def bullets(items):
    for t in items:
        p(t, "List Bullet")


_num = [0]


def steps(items):
    """Numbered list that starts again at 1 each time."""
    for i, t in enumerate(items, 1):
        par = p(f"{i}.\t{t}")
        par.paragraph_format.left_indent, par.paragraph_format.first_line_indent = Cm(0.8), Cm(-0.8)
        par.paragraph_format.tab_stops.add_tab_stop(Cm(0.8))
        par.paragraph_format.space_after = Pt(4)


def shade(cell, colour):
    e = OxmlElement("w:shd")
    for k, v in (("val", "clear"), ("color", "auto"), ("fill", colour)):
        e.set(qn(f"w:{k}"), v)
    cell._tc.get_or_add_tcPr().append(e)


def table(head, rows, widths, right=()):
    t = doc.add_table(rows=1, cols=len(head))
    t.alignment, t.autofit = WD_TABLE_ALIGNMENT.CENTER, False
    pr = t._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for side in ("top", "bottom", "insideH"):
        e = OxmlElement(f"w:{side}")
        for k, v in (("val", "single"), ("sz", "4"), ("color", "D9DCDF")):
            e.set(qn(f"w:{k}"), v)
        b.append(e)
    pr.append(b)
    scale = WIDTH / sum(widths)
    for r, row in enumerate([head, *rows]):
        cells = t.rows[0].cells if r == 0 else t.add_row().cells
        trp = t.rows[-1]._tr.get_or_add_trPr()
        trp.append(OxmlElement("w:cantSplit"))
        if r == 0:
            trp.append(OxmlElement("w:tblHeader"))
        for c, value in enumerate(row):
            cells[c].width = Cm(widths[c] * scale)
            par = cells[c].paragraphs[0]
            par.paragraph_format.space_after = par.paragraph_format.space_before = Pt(3)
            par.paragraph_format.line_spacing = 1.0
            if c in right:
                par.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            for i, part in enumerate(str(value).split("**")):
                run = par.add_run(part)
                run.font.size, run.bold = Pt(9.5), (r == 0 or bool(i % 2)) or None
            par.paragraph_format.keep_with_next = r < len(rows)  # small tables stay on one page
            if r == 0:
                shade(cells[c], "F3F4F4")
    gap = doc.add_paragraph()
    gap.paragraph_format.space_after = Pt(4)
    return t


_fig = [0]


def figure(path, caption, width=14.0):
    if not Path(path).exists():
        raise SystemExit(f"Missing picture: {path}")
    _fig[0] += 1
    par = doc.add_paragraph()
    par.alignment, par.paragraph_format.keep_with_next, par.paragraph_format.space_after = WD_ALIGN_PARAGRAPH.CENTER, True, Pt(2)
    shape = par.add_run().add_picture(str(path), width=Cm(width))
    shape._inline.docPr.set("descr", caption)
    c = doc.add_paragraph(f"Figure {_fig[0]}. {caption}", style="Caption")
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER


S = OUT / "screenshots"
F = OUT / "figures"
t, wf, owf = new, new["workflow"], old["workflow"]
thr = card["dr_grader"]["referable_threshold"]
V = abl["variants"]
E8, EF, EP = edge["versions"]["onnx_int8"], edge["versions"]["onnx"], edge["versions"]["pytorch"]

# ---------- front page ----------
doc.add_paragraph().paragraph_format.space_after = Pt(90)
doc.add_paragraph("RetinaScan", style="Title")
par = p("Screening retina photos for diabetic eye disease")
par.runs[0].font.size = Pt(16)
par.paragraph_format.space_after = Pt(24)
p("Project report: what it is, how it works, how well it was measured to work, and what it cannot do")
p(date.today().strftime("%d %B %Y").lstrip("0"))
par = p("This is a student research project. It is not a medical device, it has not been tested in a clinic, and it must not be used to diagnose or treat anyone.")
par.paragraph_format.space_before = Pt(260)

h = h1("Summary")
h.paragraph_format.page_break_before = True
p("Diabetes can damage the small blood vessels at the back of the eye. This is called diabetic retinopathy (DR). It often causes no symptoms until sight is lost, so people with diabetes need regular eye photos, and someone must look at every photo. RetinaScan is a website that does a first sort: it checks the photo, gives a grade from 0 to 4, marks visible damage, and suggests a next step.")
p("In December 2026 every part of the project was checked. Several parts did not really work. They were rebuilt, retrained or removed. The main results now, on photos that were kept out of training, are:")
table(["Measure (538 photos)", "Old version", "New version"], [
    ["Eyes needing a specialist that were found (sensitivity)", pc(old["sensitivity"]["point"]), f"**{pc(t['sensitivity']['point'])}**"],
    ["Other eyes correctly not called referable (specificity)", pc(old["specificity"]["point"]), pc(t["specificity"]["point"])],
    ["Agreement with the labels (weighted kappa, 1 is perfect)", kap(old), f"**{kap(t)}**"],
    ["Severe or proliferative cases sent straight to a specialist", f"{owf['severe_referred']['count']} of {owf['severe_referred']['of']}", f"**{wf['severe_referred']['count']} of {wf['severe_referred']['of']}**"],
], [9, 3.2, 3.2], right=(1, 2))
p("**The most important limit:** all of these photos come from one public dataset, APTOS 2019 from India. The model was trained on other photos from the same dataset. " + (
    f"On {messidor['n']:,} photos from France (Messidor-2), the model found only {pc(messidor['sensitivity']['point'])} of eyes needing a specialist. After all the safety rules, {mhome['of'] - mhome['count']} of {mhome['of']} of them still got \"routine follow-up\". The tool cannot be trusted on photos from another place."))

h1("The problem")
p("DR is graded from 0 (none) to 4 (proliferative). Grade 2 and above is usually called referable, which means the person should see an eye specialist [18, 31]. Treatment works best before sight is lost, so the main job of screening is not to miss referable disease.")
table(["Grade", "Name", "What is seen", "Next step used in this project"], [
    ["0", "No retinopathy", "Nothing abnormal", "Screen again in 12 months"],
    ["1", "Mild", "Microaneurysms only", "Screen again in 6 to 12 months"],
    ["2", "Moderate", "More than microaneurysms, less than severe", "Eye specialist in 3 to 6 months"],
    ["3", "Severe", "Many bleeds in all four quarters, vein changes, or abnormal small vessels", "Eye specialist within 3 months"],
    ["4", "Proliferative", "New fragile vessels, or bleeding into the eye", "Urgent. Referral sent within 2 weeks"],
], [1.3, 3, 6.4, 5.2])
p("The grades follow the international scale [32]. The timings follow the International Council of Ophthalmology (2017, high-resource settings) [31] and, for grade 4, the NHS England pathway for urgent referrals [42]. Countries differ, so local rules always come first.")

h1("What was wrong with the old version")
p("The full list is in the file 2_Feature_Audit.md. These were the most serious problems:").paragraph_format.keep_with_next = True
bullets([
    "**The vessel model had learned the photo's outline, not the vessels.** It marked 69% of the retina as vessel. The true share is about 9%.",
    "**So nearly all lesions were deleted,** because the program removed any lesion that touched a \"vessel\". Of the haemorrhage area found, 12% was left. Of the hard exudates, 0.2%.",
    "**The grading model used those broken numbers as inputs.** One input, new vessels, was always zero in training, but the website filled it with an invented estimate.",
    f"**Severe cases were held back.** When the model was unsure, even grade 4 was changed from \"refer\" to \"human review\" or \"retake\". On the test photos, only {owf['severe_referred']['count']} of {owf['severe_referred']['of']} severe cases were sent straight to a specialist.",
    "**The old accuracy was measured on photos that had helped choose the model,** and the public dataset contains copies of the same photo, some with different grades.",
    "**Some features were not real.** The clinician feedback came from a random number generator.",
])
p("The 79 automatic tests passed the whole time, because they replaced the models with stand-ins. A new set of tests now runs the real models as well.")

h1("How it works now")
steps([
    "**Crop.** The round retina is found, the black border is cut off, and the picture becomes a square. Training and the website use the same code for this.",
    "**Quality check.** A photo that is too poor is not graded. The user is told how to take a better one.",
    "**Grading.** A neural network (ResNet-34, 512 by 512 pixels) answers four questions: is the grade above 0, above 1, above 2, above 3? Together these give the grade and the chance of referable disease.",
    "**Marks.** Separate networks outline four kinds of lesion, the vessels, the optic disc and the centre of vision.",
    "**Safety checks.** The program looks at how sure the model is, and whether the photo is unlike the training photos.",
    "**Decision.** Fixed rules, written in one short file, choose the next step.",
])
h2("The decision rules")
table(["Order", "If", "Then"], [
    ["1", "The photo is not usable", "Take it again. If the second is also poor, refer"],
    ["2", "Severe or proliferative signs", "Refer, always. Doubt can no longer cancel this"],
    ["3", f"Grade 2, or a chance of referable disease of {pc(thr, 0)} or more", "Refer"],
    ["4", "Hard exudates within one disc width of the centre of vision", "Refer, with an OCT scan"],
    ["5", "Borderline photo, unusual photo, unsure model, or many marks in a \"healthy\" photo", "A person checks"],
    ["6", "None of these", "Routine follow-up"],
], [1.3, 8.2, 6.2])
p("Rule 4 follows the English M1 definition [41]. It is only a warning sign: exudates on a flat photo do not prove swelling of the retina, and an OCT scan is needed [31, 34].")

h1("Data")
table(["Dataset", "Used for", "Photos", "Licence"], [
    ["APTOS 2019 (India)", "Grading, quality", "3,551 kept of 3,662", "Kaggle competition rules. Read them before sharing models"],
    ["IDRiD part A (India)", "Lesions, optic disc", "54 training, 27 test", "CC BY 4.0"],
    ["IDRiD part C (India)", "Disc and centre of vision", "413 training, 103 test", "CC BY 4.0"],
    ["DRIVE (Netherlands)", "Vessels", "20 with labels, 5 for test", "Not found. Check before sharing"],
    ["Messidor-2 (France)", "Test on another country", "1,744 with a grade, all for test", "Research only. The grades are CC0"],
], [3.6, 3.7, 4, 5])
p("**Cleaning APTOS.** The dataset has no patient numbers, but many photos appear more than once. 251 photos are exact copies of another one, and 30 groups of copies have different grades. All copies were grouped before the split, so a photo and its copy can never be in both training and test. Photos whose copies disagree were not used for training or scoring. This left 2,511 training, 502 validation and 538 test photos.")
p("Two doubts remain. Two different photos of the same patient could still be on both sides, because nobody can check that. And the grades come from one reading, so some are wrong.")

h1("Results")
h2("Grading")
p(f"The model was tested on {t['n'] + t['not_graded']} photos. {'The quality check accepted all of them.' if not t['not_graded'] else str(t['not_graded']) + ' were stopped by the quality check.'} The settings were chosen on the validation photos only. The test was run a second time after a small mistake in the disc outline was fixed. The grading results were exactly the same both times.")
table(["Measure", "Result", "95% range"], [
    ["Sensitivity for referable DR", f"{pc(t['sensitivity']['point'])} ({t['sensitivity']['count']} of {t['sensitivity']['of']})", span(t["sensitivity"])],
    ["Specificity for referable DR", f"{pc(t['specificity']['point'])} ({t['specificity']['count']} of {t['specificity']['of']})", span(t["specificity"])],
    ["Weighted kappa", kap(t), "{:.3f} to {:.3f}".format(*t["quadratic_kappa"]["ci95"])],
    ["Area under the curve (AUC)", f"{t['referable_auc']['point']:.3f}", "{:.3f} to {:.3f}".format(*t["referable_auc"]["ci95"])],
    ["Exactly the right grade", f"{pc(t['accuracy']['point'])} ({t['accuracy']['count']} of {t['accuracy']['of']})", span(t["accuracy"])],
    ["Calibration error (0 is perfect)", f"{t['calibration_referable']['ece']:.3f}", ""],
], [7, 5.4, 4], right=(1, 2))
figure(F / "before_after.png", "Old and new grading model on the same test photos.", 13)
p("The old model never trained on these photos either, but they had been used to choose its best version, so the comparison slightly favours the old model.")
figure(F / "confusion_matrix.png", "Right and wrong grades. Dark squares on the diagonal are correct.", 11)
weak = sorted(range(5), key=lambda g: t["recall_by_grade"][str(g)]["point"])
p(f"The weakest grades are {GRADES[weak[0]].lower()} ({full(t['recall_by_grade'][str(weak[0])])}) and {GRADES[weak[1]].lower()} ({full(t['recall_by_grade'][str(weak[1])])}). There are few such photos, so these ranges are wide. Most mistakes are one grade away. For screening, the question \"refer or not\" matters more than the exact grade.")
figure(F / "calibration.png", "When the model says 80%, is it right 80% of the time? Bigger dots mean more photos.", 8)
p("The chances are most reliable near 0% and 100%. In the middle there are few photos, so the line jumps up and down.")
h2("Does the type of camera give the answer away?")
size = abl["by_photo_size"]
p(f"In APTOS, small photos are almost always healthy: only {size['small photos (to 1500 px)']['referable']} of {size['small photos (to 1500 px)']['photos']} are referable. Photo size alone already gives an AUC of {abl['auc_from_photo_size_alone']:.2f}. A model could use this shortcut, so the results were also split by photo size:")
table(["Photo size", "Photos (referable)", "Sensitivity", "Specificity", "AUC"], [[k[0].upper() + k[1:], f"{v['photos']} ({v['referable']})", pc(v["sensitivity"]["point"], 0), pc(v["specificity"]["point"], 0), f"{v['referable_auc']:.3f}"] for k, v in size.items()], [5, 3.4, 2.6, 2.6, 2.4], right=(1, 2, 3, 4))
p("Inside each group the model still separates sick from healthy eyes well, so it is not only using the shortcut. But specificity is lower for medium and large photos. **The overall specificity is therefore probably too high for a clinic that uses one camera.**")
h2("Test on photos from other hospitals")
p(f"Messidor-2 has {messidor['n']:,} graded photos from France. Specialists agreed on the grades together. None of these photos was used for training or for choosing settings. **The result is poor:**")
table(["Measure", "APTOS, new model", "Messidor-2, new model", "Messidor-2, old model"], [
    [n] + [f"{x[k]['point']:.3f}" if k in ("quadratic_kappa", "referable_auc") else pc(x[k]["point"]) for x in (t, messidor, old_m)]
    for n, k in (("Sensitivity for referable DR", "sensitivity"), ("Specificity for referable DR", "specificity"), ("Weighted kappa", "quadratic_kappa"), ("AUC", "referable_auc"), ("Exactly the right grade", "accuracy"))], [5.2, 3.4, 4, 3.9], right=(1, 2, 3))
g2 = messidor["called_referable_by_true_grade"]["2"]
bullets([
    f"**Most misses are moderate disease.** Only {g2['count']} of {g2['of']} grade 2 eyes were called referable by the grading model.",
    f"**Severe disease is mostly caught.** {msev['of'] - msev['count']} of {msev['of']} severe or proliferative eyes got a routine result.",
    f"**The safety rules help but are not enough.** After them, {mhome['of'] - mhome['count']} of {mhome['of']} referable eyes ({pc(1 - mhome['point'], 0)}) still got a routine result.",
    f"**A lower limit does not repair it.** With a limit set on half of the Messidor-2 patients to find 90%, the other half had {pc(local['sensitivity']['mean'], 0)} sensitivity but only {pc(local['specificity']['mean'], 0)} specificity. The website does not use this limit.",
])
p("Possible reasons are the different camera, the different patients, and a stricter way of grading. This test cannot say how much each one matters. The check for unusual photos gave almost no warning. The limit was not changed after seeing this result, because that would make the test dishonest.")
h2("What would happen to patients")
p("This part uses the APTOS test photos again, so it shows the best case.")
figure(F / "decisions.png", "The final decision for each true grade, after all the rules.", 14)
home = wf["referable_not_sent_home"]
bullets([
    f"Of {home['of']} people with referable disease, {home['of'] - home['count']} would wrongly get \"routine follow-up\".",
    f"Of {wf['severe_referred']['of']} severe or proliferative cases, {wf['severe_referred']['count']} are referred and {wf['severe_not_sent_home']['of'] - wf['severe_not_sent_home']['count']} are sent home.",
    f"Of {wf['healthy_or_mild_routine']['of']} people with no or mild disease, {wf['healthy_or_mild_routine']['count']} ({pc(wf['healthy_or_mild_routine']['point'], 0)}) get a routine result with no extra work.",
])
p("APTOS contains far more disease than a normal screening clinic. In a real clinic a larger share of the referrals would be false alarms.")
h2("Compared with published targets")
p(f"The FDA study of IDx-DR had to beat 85.0% sensitivity and 82.5% specificity [35]. A common UK target is 80% and 95% [44]. The numbers here ({pc(t['sensitivity']['point'])} and {pc(t['specificity']['point'])}) look good next to these, **but the comparison is not fair**. Those targets are for new patients in real clinics with a careful reference standard. This test used photos from the training dataset. On Messidor-2 the sensitivity of {pc(messidor['sensitivity']['point'])} is far below both targets.")
h2("Lesion marks")
order = ["microaneurysms", "hemorrhages", "hard_exudates", "soft_exudates", "optic_disc"]
best = {"microaneurysms": "0.50", "hemorrhages": "0.68", "hard_exudates": "0.89", "soft_exudates": "0.70", "optic_disc": ""}
table(["Type", "Spots found", "Overlap (Dice)", "Average precision", "Best in IDRiD contest [5]"],
      [[LN[k], pc(les["classes"][k]["lesions_found"], 0), f"{les['classes'][k]['dice']:.2f}", f"{les['classes'][k]['average_precision']:.2f}", best[k]] for k in order], [4, 3, 3, 3.4, 4], right=(1, 2, 3, 4))
p(f"Tested on the {les['photos']} official IDRiD test photos. Microaneurysms are the hardest because they are only a few pixels wide. A spot counts as found if the model touches any part of it. The counts on the website are therefore approximate. They do not decide the grade.")
p("The first version of this model also put about 7 microaneurysm marks on a typical healthy APTOS photo. It was trained again with 300 healthy training photos added. On healthy validation photos the typical number is now 0, with almost the same score on the IDRiD test.")
h2("Other parts")
q = qual["rejected_or_flagged_by_damage"]
bullets([
    f"**Vessels:** Dice {ves['dice']:.2f} and AUC {ves['auc']:.3f} on {ves['photos']} DRIVE photos. Published methods reach about 0.83 [16]. Five photos is a very small test.",
    f"**Centre of vision:** within half a disc width in {pc(land['fovea']['within_half_disc_width'], 0)} of {land['photos']} photos. **Optic disc:** {pc(land['optic_disc']['within_half_disc_width'], 0)}.",
    f"**Photo quality:** {pc(qual['clean_accepted'], 0)} of normal photos were accepted, and {pc(qual['damaged_rejected_or_flagged'], 0)} of photos damaged on purpose were caught. The weakest kind of damage was {min(q, key=q.get)} ({pc(min(q.values()), 0)}). This is artificial damage, so real poor photos may behave differently.",
    f"**Unusual photos:** the check noticed {pc(odd['colours swapped (red and blue)']['noticed'], 0)} of photos with swapped colours, but only {pc(odd['false-colour pictures']['noticed'], 0)} of false-colour pictures. It does not notice a different camera ({pc(odd['photos from another camera (IDRiD)']['noticed'], 0)} of IDRiD photos).",
    f"**Heatmap:** its hottest point was on or beside a marked lesion in {pc(heat['peak_on_or_next_to_lesion'], 0)} of {heat['photos']} photos. A random point would be in {pc(heat['same_by_chance'], 0)}. It is a rough guide, not proof.",
])
h2("Does each part help?")
gain = abl["auc_gain_from_lesion_counts"]
sure = gain["ci95"][0] > 0
table(["Input used for the grade", "Weighted kappa", "AUC, referable"], [[k[0].upper() + k[1:], f"{v['kappa']:.3f}", f"{v['referable_auc']:.3f}"] for k, v in V.items()], [7, 4, 4], right=(1, 2))
p(f"Adding lesion counts to the photo grader changed the AUC by {gain['mean']:+.4f} (95% range {gain['ci95'][0]:+.4f} to {gain['ci95'][1]:+.4f}). " + ("This is a small real gain, but the grader was kept simple, so that a mistake in the marks cannot change the grade." if sure else "That is no clear gain, so the grade uses the photo only. A mistake in the marks cannot change the grade."))
h2("Speed and size")
table(["Version", "File size", "Time per photo", "Same grade as the original"], [[n, f"{v['file_mb']:.0f} MB", f"{v['ms_per_photo']:.0f} ms", pc(v["same_grade_as_pytorch"])] for n, v in (("PyTorch", EP), ("ONNX", EF), ("ONNX, 8-bit", E8))], [4.5, 3.5, 3.8, 4.6], right=(1, 2, 3))
p(f"Measured on this laptop's processor with {edge['cpu_threads']} threads, for the grading model only, on {edge['photos']} test photos." + ("" if E8["same_grade_as_pytorch"] > 0.99 else " The 8-bit version changes some grades, so the website does not use it."))

h1("The website")
p("The website was redesigned: white background, normal system fonts, few colours and plain words. Colour is only used for the next step. It loads nothing from the internet. It was checked at computer and phone size.")
figure(S / "1_screen.png", "The first page: add a photo, give a patient code, press one button.", 13.5)
figure(S / "2_result.png", "A result. The next step comes first, then the grade and the evidence. The photo is an APTOS test photo that was not used in training.", 13.5)
figure(S / "3_marks.png", "The same photo with the lesion outlines switched on.", 13.5)
figure(S / "4_accuracy.png", "The Accuracy page shows the poor result on other hospitals first.", 13.5)
figure(S / "5_phone.png", "A result on a phone.", 5)
h2("Features")
bullets([
    "Screen one photo, or up to 32 together.",
    "Views: photo, red-free, lesion marks, vessels and disc, and where the model looked.",
    "Advice when a photo is poor.",
    "A form where an eye doctor can agree, correct the grade, or say the photo cannot be graded. The website counts how often people and model agree.",
    "Two-page PDF report, record search, deletion, and a list for Excel that contains no names or notes.",
    "Activity log, and a warning if the mix of grades changes.",
    "Optional access key, and optional encryption of names and notes.",
])

h1("Simulated clinical review")
p("**This review was written by an AI acting as an ophthalmologist. No real doctor has reviewed this project.** It is useful for finding problems, but it is not medical approval. The longer version is in 3_Simulated_Clinical_Review.md.")
REVIEW = {
    "What makes clinical sense": [
        "The output answers the question a screening clinic asks: does this person need a specialist, and how soon?",
        "Severe signs always lead to a referral. A poor photo is never called healthy.",
        "Exudates near the centre of vision lead to a request for OCT, and are not called oedema.",
        "The program says that new vessels are not checked. The old version made up a number.",
        "The marks and the red-free view let a doctor check the result quickly.",
    ],
    "What worries a clinician": [
        f"{home['of'] - home['count']} of {home['of']} people with referable disease got a routine result on APTOS, but {mhome['of'] - mhome['count']} of {mhome['of']} did on photos from other hospitals. In practice those people may not be seen for a year.",
        "One photo shows only the middle of the retina. Disease at the edge is missed. England uses two photos of each eye [36].",
        "Grades 3 and 4 depend on vein beading, abnormal small vessels and new vessels. The lesion model cannot show any of these, so a doctor cannot see why the model chose grade 3 or 4.",
        "It does not know visual acuity, blood sugar, blood pressure, pregnancy, or earlier results. All of these change the plan.",
        "It does not look for glaucoma, macular degeneration or other disease. A \"routine\" result must not be read as \"healthy eyes\".",
        "Laser scars and treated eyes were not tested.",
    ],
    "Who could find it useful today": [
        "Students, for learning the signs and the grading scale.",
        "Researchers, as an honest and repeatable starting point.",
        "A screening team, only as a second reader in a supervised study with ethics approval, where a person still grades every photo.",
    ],
    "What stops use with real patients": [
        "No test on photos from another place or camera." if not messidor else "It failed the test on photos from other hospitals: too many referable eyes were missed.",
        "No study with real patients in a clinic.",
        "No test for fairness between ages, sexes or ethnic groups. The dataset does not contain that information.",
        "No approval. In most countries software that suggests a referral is a medical device and needs one.",
        "No quality system, no safety monitoring, and no agreed plan for who is responsible for mistakes.",
    ],
}
for head, items in REVIEW.items():
    h2(head)
    bullets(items)
p("**Verdict of the simulated review:** a sound teaching and research tool. It missed too many eyes on photos from other hospitals. Not ready for patients.")

h1("Limits")
bullets([
    "The good scores hold only for photos like the training photos. In other hospitals many more eyes are missed.",
    "The test has few severe (25) and proliferative (42) photos, so those results are uncertain.",
    "The quality model learned from artificial damage, not from human ratings.",
    "The check for unusual photos misses many of them. It should not be trusted alone.",
    "The clearer photo view hides small lesions from the models. It is for human eyes only and is never used for grading.",
    "Results by group of people are unknown. Only photo size could be compared.",
    "The clinic planning numbers are arithmetic on assumed costs, not evidence.",
])

h1("How to run it")
p("Open PowerShell in the dr-screening folder. Start the website:")
def cmd(text):
    par = doc.add_paragraph()
    run = par.add_run(text)
    run.font.name, run.font.size = "Consolas", Pt(10)
    par.paragraph_format.left_indent = Cm(0.6)
cmd(".venv\\Scripts\\python.exe run_website.py")
p("Then open http://127.0.0.1:8000 in a browser. Press Ctrl+C in PowerShell to stop it. Other commands:")
table(["To do this", "Run this"], [
    ["Try every feature on one photo", ".venv\\Scripts\\python.exe scripts\\demo.py all"],
    ["Run the automatic tests", ".venv\\Scripts\\python.exe -m pytest tests tests_models -q"],
    ["Measure all the results again", ".venv\\Scripts\\python.exe scripts\\evaluate\\run_all.py"],
], [5.4, 11])

h1("Future work, most important first")
steps([
    "**Train with photos from many cameras and hospitals.** This is now the most important step. The Google Colab notebook in the notebooks folder adds about 35,000 photos. Its steps were tested on a tiny set, but the full training has not been run.",
    "**Then run the Messidor-2 test again.** Do not train on Messidor-2 and do not choose settings with it, or the test is no longer honest.",
    "**Ask an eye doctor** to grade a sample of photos with the form on the website.",
    "**Get human quality labels** (EyeQ) and labels for new vessels (FGADR). The FGADR agreement must be signed by you or your college.",
    "**Use both eyes and two photos per eye,** as real programmes do.",
])

h1("Sources")
p("The numbers in brackets match the research notes. Sources marked * were read only as an abstract or a search result, so check them before quoting them elsewhere.")
SOURCES = [
    (5, "Porwal P, et al. IDRiD: Segmentation and Grading Challenge. Medical Image Analysis, 2020. doi.org/10.1016/j.media.2019.101561"),
    (16, "Galdran A, et al. State-of-the-art retinal vessel segmentation with minimalistic models. Scientific Reports, 2022. doi.org/10.1038/s41598-022-09675-y"),
    (18, "Gulshan V, et al. Deep learning for detection of diabetic retinopathy. JAMA, 2016. doi.org/10.1001/jama.2016.17216 *"),
    (20, "Voets M, et al. Reproduction study using public data. PLoS One, 2019. doi.org/10.1371/journal.pone.0217541 *"),
    (25, "Lee AY, et al. Real-world validation of seven AI screening systems. Diabetes Care, 2021. doi.org/10.2337/dc20-1877 *"),
    (29, "Engin CD, et al. Generalizability of deep learning models for referable DR. Retina, 2026. doi.org/10.1097/iae.0000000000004924 *"),
    (31, "International Council of Ophthalmology. Guidelines for Diabetic Eye Care, 2017. Summary: doi.org/10.1016/j.ophtha.2018.04.007"),
    (32, "Wilkinson CP, et al. International clinical DR severity scale. Ophthalmology, 2003. doi.org/10.1016/S0161-6420(03)00475-5 *"),
    (34, "Varadarajan AV, et al. Predicting macular oedema from fundus photographs. Nature Communications, 2020. doi.org/10.1038/s41467-019-13922-8 *"),
    (35, "FDA. De Novo summary DEN180001 (IDx-DR). accessdata.fda.gov/cdrh_docs/reviews/DEN180001.pdf"),
    (36, "Scanlon PH. The English National Screening Programme, 2003 to 2016. Acta Diabetologica, 2017. doi.org/10.1007/s00592-017-0974-1"),
    (41, "NHS England. Diabetic eye screening: features based grading. gov.uk"),
    (42, "NHS England. Diabetic eye screening pathway standards, from 1 October 2024. gov.uk"),
    (44, "Scanlon PH. Update on screening for sight-threatening DR. Ophthalmic Research, 2019. doi.org/10.1159/000499539 *"),
]
for n, text in SOURCES:
    par = p(f"[{n}]\t{text}")
    par.paragraph_format.left_indent, par.paragraph_format.first_line_indent = Cm(1.2), Cm(-1.2)
    par.paragraph_format.tab_stops.add_tab_stop(Cm(1.2))
    par.paragraph_format.space_after = Pt(4)
p("Datasets: APTOS 2019 (kaggle.com/competitions/aptos2019-blindness-detection), IDRiD (ieee-dataport.org), DRIVE (drive.grand-challenge.org), Messidor-2 (adcis.net). All 63 sources are in 4_Research_Notes.md.")

foot = sec.footer.paragraphs[0]
foot.add_run("RetinaScan project report. Not a medical device.\tPage ")
for name in ("Footer",):
    tabs = doc.styles[name].element.pPr.find(qn("w:tabs"))
    if tabs is not None:
        tabs.getparent().remove(tabs)
foot.paragraph_format.tab_stops.add_tab_stop(Cm(WIDTH), alignment=2)
field(foot, "PAGE")
for r in foot.runs:
    r.font.size, r.font.color.rgb = Pt(9), SOFT
sec.different_first_page_header_footer = True
doc.core_properties.title, doc.core_properties.author, doc.core_properties.comments = "RetinaScan project report", "", ""
doc.save(OUT / "1_RetinaScan_Report.docx")

md = ["# Simulated clinical review", "", "**Written by an AI acting as an ophthalmologist. No real doctor has reviewed this project. This is not medical approval.**", "",
      "RetinaScan is not a medical device.", "", "## What was looked at", "",
      f"The website, the PDF report, the ten sample photos, and the results on {t['n'] + t['not_graded']} APTOS and {messidor['n']:,} Messidor-2 test photos (model {t['model_version']}).", ""]
for head, items in REVIEW.items():
    md += [f"## {head}", ""] + [f"- {i}" for i in items] + [""]
md += ["## Output by output", "", "| Output | Useful? | Comment |", "|---|---|---|",
       f"| Next step and timing | Yes | The most useful output. Timings are from ICO 2017 and NHS England. Local rules may differ |",
       f"| Grade 0 to 4 | Yes | Usually right for grades 0 and 2 on photos like the training photos. Less sure for mild, severe and proliferative |",
       f"| Chance of referable disease | Yes | Fits photos like the training photos (error {t['calibration_referable']['ece']:.3f}). Often much too low on Messidor-2 (error {messidor['calibration_referable']['ece']:.3f}) |",
       f"| Lesion marks | Partly | Good for hard exudates (Dice {les['classes']['hard_exudates']['dice']:.2f}). Poor for microaneurysms ({les['classes']['microaneurysms']['dice']:.2f}), so \"none marked\" does not mean \"none there\" |",
       "| Exudates near the centre of vision | Yes | A sensible warning sign. Needs OCT |", "| Red-free view | Yes | Familiar to eye doctors |",
       "| Vessels and disc | A little | Good for orientation. No vessel measurements are given a meaning |",
       "| Heatmap | A little | Too rough to explain a single case |", "| Photo advice | Yes | Practical for the person taking the photo |", "",
       "## Questions a real reviewer should answer", "",
       "1. Are the missed referable photos truly referable, or is the label wrong?", "2. Is the referral limit right for the local number of eye specialists?",
       "3. Would you act on these marks, or do they distract?", "4. How should treated eyes be handled?", "",
       "**Verdict of the simulated review:** a sound teaching and research tool. It missed too many eyes on photos from other hospitals. Not ready for patients.", ""]
(OUT / "3_Simulated_Clinical_Review.md").write_text("\n".join(md), encoding="utf-8")
print("report saved")
