
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
print("Loading dataset...")

data = pd.read_csv(
    "dataset/train_data.txt",
    sep=r"\s*:::\s*",
    engine="python",
    header=None,
    names=["ID", "TITLE", "GENRE", "DESCRIPTION"],
    on_bad_lines="warn"
)

data = data.dropna(subset=["GENRE", "DESCRIPTION"])

X = data["DESCRIPTION"]
y = data["GENRE"]

# Split dataset (same settings used during training)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load trained model
print("Loading trained model...")

model = joblib.load("models/movie_genre_model.pkl")

# Predict genres
print("Evaluating model...")

predictions = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

# Generate classification report
report = classification_report(
    y_test,
    predictions,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

# Create reports folder
os.makedirs("reports", exist_ok=True)

# Save classification report
report_df.to_csv("reports/classification_report.csv")

print("\nClassification report saved!")

# Plot top 10 genres by F1-score
genre_scores = report_df.drop(
    ["accuracy", "macro avg", "weighted avg"],
    errors="ignore"
)

top_genres = genre_scores.sort_values(
    by="f1-score",
    ascending=False
).head(10)

plt.figure(figsize=(10, 6))
plt.bar(top_genres.index, top_genres["f1-score"])
plt.title("Top 10 Movie Genres - F1 Score")
plt.xlabel("Movie Genre")
plt.ylabel("F1 Score")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("reports/genre_performance.png")
plt.show()

print("\nGraph saved successfully!")
print("Evaluation completed!")
