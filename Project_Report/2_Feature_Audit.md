# Feature audit

What the project did before December 2026, what was wrong, and what happened to each part.
Every "before" entry comes from running the old code. The original project is saved in
`_backup_before_audit_20261223`, next to the project folder.

## The most serious problems found

1. **The vessel model had learned the wrong thing.** It was trained on the outline of the photo, not on the vessels.
   Its overlap (Dice) with true vessels was 0.22, but 0.995 with the photo outline. It marked 69% of the retina as vessel; the true share is about 9%.
2. **Because of that, almost all lesions were deleted.** The program removed any lesion that touched a "vessel".
   For haemorrhages, 12% of the marked area was left. For hard exudates, 0.2% was left. The microaneurysm model found nothing correct at all.
3. **The grading model used those broken lesion numbers** as eight of its inputs. One of them, new vessels, was always zero in training, but the website filled it with an invented estimate.
4. **Severe cases could be held back.** If the model was unsure, or the (broken) lesion evidence was weak, even grade 4 was changed from "refer" to "human review".
5. **The accuracy was measured on photos that had helped choose the model.** All 550 test photos were inside the set used to pick the best training round, and 36 had exact copies elsewhere in the data.
6. **Some features were not real.** The "clinician feedback" was a random number generator. Anonymising and encrypting were messages on the screen. The lesion preservation test always answered 1.0.
7. The 79 automatic tests passed the whole time, because they replaced the models with stand-ins.

## Every feature

| Feature | Before | What was done | Now |
|---|---|---|---|
| Grading 0 to 4 | Partly worked. Used broken lesion inputs | New model trained on cleaned data, photo only | Works, tested on 538 unseen photos |
| Chance of referable disease | Worked, limit fixed at 50% | Calibrated. Limit chosen on validation photos | Works |
| Lesion marks | Broken | New model for 4 lesion types, with healthy photos added so it marks far fewer healthy eyes | Works, with clear limits. Misses many small spots |
| Vessels | Broken (wrong training labels) | Retrained on true vessel labels | Works |
| Optic disc | Worked | Now part of the lesion model | Works |
| Centre of vision (fovea) | Broken training, not used | New model, now used for the macula check | Works |
| Exudates near the centre of vision | Did not exist | Added, with a referral rule | Works as a rule. Not compared with OCT |
| New vessels | Invented number | Removed. The website says "Not checked" | Honestly not available. Needs labelled data |
| Photo quality | Learned from a formula, not from people | New model taught with photos damaged on purpose | Works on artificial damage. No human labels |
| Advice for retaking | Worked, one tip was wrong (brighter room) | Rewritten | Works |
| Clearer photo view | Made dark photos darker | Fixed. A red-free view was added | Works for human eyes only. Our own check shows it hides small lesions from the models |
| Lesion preservation check | Placeholder | Runs the real lesion model before and after | Works |
| Heatmap | Real, but hard to read | Kept, tied to the question that decided the grade | Works as a rough guide only |
| Unusual photo check | Reference included test photos | Rebuilt from training photos. A colour rule was added | Partly works. Catches swapped colours, misses most false-colour pictures and does not notice a new camera |
| "Domain shift" | Same calculation under a second name | Removed | Merged with the check above |
| Uncertainty | Worked | Kept, both methods | Works |
| Decision rules | Unsafe for severe cases | Rewritten, with timing and urgency | Works, 15 tests |
| What-if test | Always "no change" | Paints out marked lesions and grades again | Works |
| Evidence-based grading | Crashed | Replaced by a rule that flags many marks in a "healthy" photo | Works |
| Clinician feedback | Random simulated doctor | Real form on each result, saved and counted | Works |
| PDF report | Worked | Redesigned, two pages | Works |
| Records, search, delete, CSV | Worked | Redesigned | Works |
| Several photos at once | Server only, no page | Page added | Works |
| Activity log and grade changes | Worked | Merged into one page | Works |
| Access key, upload checks, rate limit | Worked | Kept | Works |
| Encrypting names and notes | Worked if a key was set | Kept | Works |
| Removing hidden photo data | Placeholder | Real, tested | Works |
| Small computers (ONNX) | Worked, demo crashed | New export with size and speed test | Works, see report for 8-bit limits |
| Comparison of parts (ablation) | Printed "not available" | Real test | Works |
| Old against new | Printed "not available" | Real test on the same photos | Works |
| Test on another dataset | Random labels | Real test on 1,744 Messidor-2 photos | Test works. **The result is poor: 37.9% sensitivity** |
| Fairness | No data | Tested by photo size only | **Cannot be tested for groups of people** |
| Clinic planning | No valid answer. Doctors reviewed every photo | Rewritten as one planning tool | Works, but the inputs are assumptions |
| Cloud processing | Never existed | Removed | Not available |
