
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

print("Loading movie dataset...")

# Load dataset
data = pd.read_csv(
    "dataset/train_data.txt",
    sep=r"\s*:::\s*",
    engine="python",
    header=None,
    names=["ID", "TITLE", "GENRE", "DESCRIPTION"],
    on_bad_lines="warn"
)

# Remove missing values
data = data.dropna(subset=["GENRE", "DESCRIPTION"])

X = data["DESCRIPTION"]
y = data["GENRE"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load trained model
import joblib

model = joblib.load("models/movie_genre_model.pkl")

print("Generating predictions...")

# Predict genres
y_pred = model.predict(X_test)

# Generate confusion matrix
labels = sorted(y.unique())
cm = confusion_matrix(y_test, y_pred, labels=labels)

# Create reports folder if it doesn't exist
os.makedirs("reports", exist_ok=True)

# Plot confusion matrix
plt.figure(figsize=(14, 10))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.title("Movie Genre Prediction - Confusion Matrix")
plt.xlabel("Predicted Genre")
plt.ylabel("Actual Genre")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()

# Save confusion matrix
plt.savefig("reports/confusion_matrix.png", dpi=300)

print("Confusion matrix saved successfully!")
print("Location: reports/confusion_matrix.png")

plt.show()

# Print classification report
print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred, zero_division=0))
