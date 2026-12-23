# Data to add, and how to retrain

## 1. The test on photos from other hospitals (done, poor result)

`data/raw/messidor/messidor_data.csv` holds the doctors' grades (Kaggle, `google-brain/messidor2-dr-grades`, licence CC0).
On these 1,744 French photos the model found only 37.9% of eyes needing a specialist, against 91.5% on the Indian test photos.

The next step is therefore training with photos from more places. **Never train on Messidor-2 or choose settings with it.**
Keep it for testing only. Do not use the old `grades.csv` in that folder: its grades are random numbers.

To run every test again after training:

```powershell
.venv\Scripts\python.exe scripts\evaluate\run_all.py
```

## 2. Train a bigger grading model

Use `notebooks/Train_bigger_grader_in_Colab.ipynb`. The steps are inside it. You get three files:
`dr_grader.pth`, `dr_grader.json` and `dr_grader_reference.npz`. Put them in `dr-screening/models/`,
run the command above again, and restart the website.

## 3. Better labels for the smaller models

| Need | Dataset | Where | Licence |
|---|---|---|---|
| Photo quality judged by people | EyeQ | https://github.com/HzFu/EyeQ | CC BY-NC-SA 4.0, photos come from Kaggle |
| More lesion outlines | DDR | https://github.com/nkicsl/DDR-dataset | CC BY-NC-SA 4.0 |
| New vessels (proliferative disease) | FGADR | https://csyizhou.github.io/FGADR/ | Signed agreement, non-commercial |
| Grades for the IDRiD photos | IDRiD part B | https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid | CC BY 4.0, free login |

These need some new code to read their files. Read each licence yourself before you download.

## 4. Retrain on this computer

Keep the laptop plugged in. Each step replaces the model with the same name, so copy `models/` first.

```powershell
.venv\Scripts\python.exe scripts\train\train_grader.py
```

```powershell
.venv\Scripts\python.exe scripts\train\train_segmenter.py lesions
```

```powershell
.venv\Scripts\python.exe scripts\train\train_segmenter.py vessels
```

```powershell
.venv\Scripts\python.exe scripts\train\train_landmarks.py
```

```powershell
.venv\Scripts\python.exe scripts\train\train_quality.py
```

Then calibrate and test:

```powershell
.venv\Scripts\python.exe scripts\evaluate\run_all.py
```
