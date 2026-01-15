import numpy as np
from sklearn.datasets import make_blobs

def generate_hard_margin_data(
        n_samples=100,
        random_state=42
    ):
    """
    Generates linearly separable data
    suitable for Hard Margin SVM
    """
    X, y = make_blobs(
        n_samples=n_samples,
        centers=2,
        cluster_std=1.0,   # LOW variance → separable
        random_state=random_state
    )

    # Convert labels from {0,1} → {-1,+1}
    y = np.where(y == 0, -1, 1)

    return X, y
