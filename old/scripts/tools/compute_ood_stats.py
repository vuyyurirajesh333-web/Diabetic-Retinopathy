"""
Recompute OOD / domain-shift reference statistics with PCA + empirical distances.
Saves models/ood_stats.npz used by screening pipeline.
"""

from pathlib import Path
import sys

# scripts/<category>/<file>.py -> repo root is parents[2]
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.bootstrap import setup_project_root
PROJECT_ROOT = setup_project_root()


import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA


from src.core.grading_ops import preprocess_fundus_tensor
from src.core.image_utils import load_image, resize_image
from src.core.model_registry import get_registry


def main(n_samples: int = 500, pca_dim: int = 64, seed: int = 42):
    reg = get_registry()
    model = reg.get("grading")
    if model is None:
        raise RuntimeError("Grading model not loaded; cannot compute OOD stats.")

    labels_df = pd.read_csv("data/raw/aptos/train.csv")
    n = min(n_samples, len(labels_df))
    sample_df = labels_df.sample(n=n, random_state=seed)

    feats = []
    for _, row in sample_df.iterrows():
        path = f"data/raw/aptos/{row['id_code']}.png"
        img = resize_image(load_image(path), max_width=512)
        tensor = preprocess_fundus_tensor(img)
        with torch.no_grad():
            f = model.cnn(tensor).squeeze().detach().cpu().numpy()
        feats.append(f)

    X = np.asarray(feats, dtype=np.float64)
    mean = X.mean(axis=0)
    Xc = X - mean

    dim = min(pca_dim, X.shape[0] - 1, X.shape[1])
    pca = PCA(n_components=dim, random_state=seed)
    Z = pca.fit_transform(Xc)
    # Diagonal covariance in PCA space (stable)
    var = Z.var(axis=0) + 1e-5
    inv_cov = np.diag(1.0 / var)

    mahals = []
    for z in Z:
        mahals.append(float(np.sqrt(np.maximum(z @ inv_cov @ z, 0.0))))
    mahals = np.asarray(mahals, dtype=np.float64)

    euclid = np.linalg.norm(Xc, axis=1)

    out = PROJECT_ROOT / "models" / "ood_stats.npz"
    np.savez(
        out,
        mean=mean.astype(np.float64),
        components=pca.components_.astype(np.float64),
        inv_cov=inv_cov.astype(np.float64),
        train_distances=mahals,
        train_euclidean=euclid.astype(np.float64),
        p50=float(np.percentile(mahals, 50)),
        p90=float(np.percentile(mahals, 90)),
        p95=float(np.percentile(mahals, 95)),
        p99=float(np.percentile(mahals, 99)),
        euclid_p90=float(np.percentile(euclid, 90)),
        euclid_p99=float(np.percentile(euclid, 99)),
        pca_dim=dim,
        n_samples=n,
    )
    print(f"Saved {out}")
    print(f"PCA dim={dim}, n={n}")
    print(
        "Mahalanobis percentiles:",
        {k: float(np.percentile(mahals, k)) for k in (50, 90, 95, 99)},
    )
    print(
        "Euclidean percentiles:",
        {k: float(np.percentile(euclid, k)) for k in (50, 90, 95, 99)},
    )


if __name__ == "__main__":
    main()
