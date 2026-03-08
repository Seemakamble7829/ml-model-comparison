import os
import time

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# Load dataset
data = load_breast_cancer()
X = data.data
y = data.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=5000),
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC()
}

accuracy = []
precision = []
f1 = []
names = []

# Train and evaluate
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy.append(accuracy_score(y_test, y_pred))
    precision.append(precision_score(y_test, y_pred))
    f1.append(f1_score(y_test, y_pred))
    names.append(name)

# Assemble results
results = pd.DataFrame({
    "Model": names,
    "Accuracy": accuracy,
    "Precision": precision,
    "F1 Score": f1
})

# Save outputs
ts = time.strftime("%Y%m%d-%H%M%S")
csv_path = os.path.join(OUTPUTS_DIR, f"results-{ts}.csv")
json_path = os.path.join(OUTPUTS_DIR, f"results-{ts}.json")
plot_path = os.path.join(OUTPUTS_DIR, f"comparison-{ts}.png")

results.to_csv(csv_path, index=False)
results.to_json(json_path, orient="records", indent=2)

# Plot and save
x = range(len(names))
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(x, accuracy, width=0.2, label='Accuracy')
ax.bar([i+0.2 for i in x], precision, width=0.2, label='Precision')
ax.bar([i+0.4 for i in x], f1, width=0.2, label='F1 Score')
ax.set_xticks([i+0.2 for i in x])
ax.set_xticklabels(names)
ax.legend()
ax.set_title("Comparison of 3 ML Models")
fig.tight_layout()
fig.savefig(plot_path)
plt.close(fig)

print(f"Saved: {csv_path}")
print(f"Saved: {json_path}")
print(f"Saved: {plot_path}")

# Also save/overwrite fixed "latest" files at project root for easy visibility in editor
latest_csv = os.path.join(BASE_DIR, "latest_results.csv")
latest_json = os.path.join(BASE_DIR, "latest_results.json")
latest_plot = os.path.join(BASE_DIR, "latest_comparison.png")

results.to_csv(latest_csv, index=False)
results.to_json(latest_json, orient="records", indent=2)
fig2, ax2 = plt.subplots(figsize=(8, 5))
ax2.bar(x, accuracy, width=0.2, label='Accuracy')
ax2.bar([i+0.2 for i in x], precision, width=0.2, label='Precision')
ax2.bar([i+0.4 for i in x], f1, width=0.2, label='F1 Score')
ax2.set_xticks([i+0.2 for i in x])
ax2.set_xticklabels(names)
ax2.legend()
ax2.set_title("Comparison of 3 ML Models")
fig2.tight_layout()
fig2.savefig(latest_plot)
plt.close(fig2)

print(f"Also saved latest files at: {latest_csv}, {latest_json}, {latest_plot}")
