# Legacy frontend assets

The production clinical website served by `run_website.py` is the **SPA** rooted at `frontend/index.html` with `frontend/js/app.js` and related CSS under `frontend/css/`.

The files below are **legacy** remnants from an older multi-page layout. They are **not** wired into the current FastAPI static routes or SPA and are kept only for reference or gradual migration.

| File | Notes |
|------|--------|
| `screening.html` | Old screening page |
| `clinical.css` | Styles for legacy pages |
| `screening.js` | Legacy screening UI logic |
| `dashboard.js` | Legacy dashboard helpers |
| `history.js` | Legacy history view |
| `report.js` | Legacy report view |
| `samples.js` | Legacy sample picker |

Do **not** delete these without an explicit cleanup task; new work should go through `index.html` and `js/app.js`.

**Canonical backend:** `backend/main.py` via `python run_website.py`. The older module `backend/app.py` is explicitly deprecated (see its module docstring). Legacy HTML/JS in this folder is not registered in the current SPA router.