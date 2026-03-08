import os
import io
import time

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


st.title("ML Model Comparison Dashboard")

# --- Configuration: where to save outputs ---
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# Load dataset
data = load_breast_cancer()
X = data.data
y = data.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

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

# Show results table
results = pd.DataFrame({
    "Model": names,
    "Accuracy": accuracy,
    "Precision": precision,
    "F1 Score": f1
})

st.subheader("Model Performance Comparison")
st.dataframe(results)

# Save outputs to disk with timestamped filenames
ts = time.strftime("%Y%m%d-%H%M%S")
csv_path = os.path.join(OUTPUTS_DIR, f"results-{ts}.csv")
json_path = os.path.join(OUTPUTS_DIR, f"results-{ts}.json")
plot_path = os.path.join(OUTPUTS_DIR, f"comparison-{ts}.png")

results.to_csv(csv_path, index=False)
results.to_json(json_path, orient="records", indent=2)

# Plot comparison graph and save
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

# Show plot in Streamlit
st.pyplot(fig)

# Provide download buttons for the saved outputs
with open(csv_path, "rb") as f:
    csv_bytes = f.read()

with open(json_path, "rb") as f:
    json_bytes = f.read()

with open(plot_path, "rb") as f:
    img_bytes = f.read()

st.markdown("### Download saved outputs")
st.download_button("Download results CSV", data=csv_bytes, file_name=os.path.basename(csv_path), mime="text/csv")
st.download_button("Download results JSON", data=json_bytes, file_name=os.path.basename(json_path), mime="application/json")
st.download_button("Download plot PNG", data=img_bytes, file_name=os.path.basename(plot_path), mime="image/png")

st.markdown(f"Saved outputs to `{OUTPUTS_DIR}`")