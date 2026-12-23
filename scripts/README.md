# Scripts

Run them from the `dr-screening` folder with `.venv\Scripts\python.exe`.

| Script | What it does |
|---|---|
| `demo.py list` / `demo.py all` | Shows or runs every feature on one photo |
| `data/build_cache_and_splits.py` | Finds copies in APTOS, crops the photos, makes the training, validation and test lists |
| `data/crop_photos.py` | Crops any other set of photos the same way |
| `train/train_grader.py` | Trains the grading model |
| `train/train_segmenter.py lesions` or `vessels` | Trains the lesion or vessel model |
| `train/train_landmarks.py` | Trains the optic disc and fovea model |
| `train/train_quality.py` | Trains the photo quality model |
| `evaluate/run_all.py` | Calibrates the grader and tests everything |
| `tools/build_colab_notebook.py` | Rebuilds the Colab notebook after a code change |
| `tools/generate_phi_key.py` | Makes a key for encrypting names and notes |
| `tools/cleanup_outputs.py` | Removes old temporary files (use `--dry-run` first) |
