# Simulated clinical review

**Written by an AI acting as an ophthalmologist. No real doctor has reviewed this project. This is not medical approval.**

RetinaScan is not a medical device.

## What was looked at

The website, the PDF report, the ten sample photos, and the results on 538 APTOS and 1,744 Messidor-2 test photos (model dr_grader-resnet34-512-adcab9).

## What makes clinical sense

- The output answers the question a screening clinic asks: does this person need a specialist, and how soon?
- Severe signs always lead to a referral. A poor photo is never called healthy.
- Exudates near the centre of vision lead to a request for OCT, and are not called oedema.
- The program says that new vessels are not checked. The old version made up a number.
- The marks and the red-free view let a doctor check the result quickly.

## What worries a clinician

- 2 of 213 people with referable disease got a routine result on APTOS, but 160 of 457 did on photos from other hospitals. In practice those people may not be seen for a year.
- One photo shows only the middle of the retina. Disease at the edge is missed. England uses two photos of each eye [36].
- Grades 3 and 4 depend on vein beading, abnormal small vessels and new vessels. The lesion model cannot show any of these, so a doctor cannot see why the model chose grade 3 or 4.
- It does not know visual acuity, blood sugar, blood pressure, pregnancy, or earlier results. All of these change the plan.
- It does not look for glaucoma, macular degeneration or other disease. A "routine" result must not be read as "healthy eyes".
- Laser scars and treated eyes were not tested.

## Who could find it useful today

- Students, for learning the signs and the grading scale.
- Researchers, as an honest and repeatable starting point.
- A screening team, only as a second reader in a supervised study with ethics approval, where a person still grades every photo.

## What stops use with real patients

- It failed the test on photos from other hospitals: too many referable eyes were missed.
- No study with real patients in a clinic.
- No test for fairness between ages, sexes or ethnic groups. The dataset does not contain that information.
- No approval. In most countries software that suggests a referral is a medical device and needs one.
- No quality system, no safety monitoring, and no agreed plan for who is responsible for mistakes.

## Output by output

| Output | Useful? | Comment |
|---|---|---|
| Next step and timing | Yes | The most useful output. Timings are from ICO 2017 and NHS England. Local rules may differ |
| Grade 0 to 4 | Yes | Usually right for grades 0 and 2 on photos like the training photos. Less sure for mild, severe and proliferative |
| Chance of referable disease | Yes | Fits photos like the training photos (error 0.030). Often much too low on Messidor-2 (error 0.136) |
| Lesion marks | Partly | Good for hard exudates (Dice 0.79). Poor for microaneurysms (0.49), so "none marked" does not mean "none there" |
| Exudates near the centre of vision | Yes | A sensible warning sign. Needs OCT |
| Red-free view | Yes | Familiar to eye doctors |
| Vessels and disc | A little | Good for orientation. No vessel measurements are given a meaning |
| Heatmap | A little | Too rough to explain a single case |
| Photo advice | Yes | Practical for the person taking the photo |

## Questions a real reviewer should answer

1. Are the missed referable photos truly referable, or is the label wrong?
2. Is the referral limit right for the local number of eye specialists?
3. Would you act on these marks, or do they distract?
4. How should treated eyes be handled?

**Verdict of the simulated review:** a sound teaching and research tool. It missed too many eyes on photos from other hospitals. Not ready for patients.
