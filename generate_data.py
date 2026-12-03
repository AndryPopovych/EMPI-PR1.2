import numpy as np
import pandas as pd

np.random.seed(42)

centers = [
    [2.0, 4.5],
    [6.0, 5.0],
    [3.5, 0.5],
    [-0.5, 2.0]
]
covs = [
    [[1.1, 0.6], [0.6, 1.0]],
    [[1.0, -0.5], [-0.5, 1.2]],
    [[1.2, 0.4], [0.4, 0.9]],
    [[0.9, -0.4], [-0.4, 1.1]]
]

rows = []
for label, (mean, cov) in enumerate(zip(centers, covs)):
    pts = np.random.multivariate_normal(mean, cov, size=100)
    for x1, x2 in pts:
        rows.append([round(x1, 2), round(x2, 2), label])

np.savetxt("data_multivar_nb.txt", rows, fmt="%.2f,%.2f,%d")

n_samples = 15758
actual = np.random.binomial(1, 0.5, size=n_samples)

model_rf = np.where(
    actual == 1,
    np.random.normal(0.568, 0.15, size=n_samples),
    np.random.normal(0.432, 0.15, size=n_samples)
)
model_lr = np.where(
    actual == 1,
    np.random.normal(0.546, 0.15, size=n_samples),
    np.random.normal(0.454, 0.15, size=n_samples)
)

df = pd.DataFrame({
    "actual_label": actual,
    "model_RF": np.clip(model_rf, 0.05, 0.95).round(6),
    "model_LR": np.clip(model_lr, 0.05, 0.95).round(6)
})
df.to_csv("data_metrics.csv", index=False)

print("Створено data_multivar_nb.txt та data_metrics.csv")