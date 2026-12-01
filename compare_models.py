
import pandas as pd
import os
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Step 1: Load the dataset
print("Loading movie dataset...")

data = pd.read_csv(
    "dataset/train_data.txt",
    sep=r"\s*:::\s*",
    engine="python",
    header=None,
    names=["ID", "TITLE", "GENRE", "DESCRIPTION"],
    on_bad_lines="warn"
)

# Step 2: Remove missing values
data = data.dropna(subset=["GENRE", "DESCRIPTION"])

# Step 3: Prepare input and output
X = data["DESCRIPTION"]
y = data["GENRE"]

# Step 4: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Step 5: Define machine learning algorithms
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),
    "SVM": LinearSVC(
        class_weight="balanced",
        random_state=42
    )
}

# Step 6: Train and evaluate each model
results = []

for name, classifier in models.items():

    print(f"\nTraining {name}...")

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_features=50000
        )),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test, predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test, predictions,
        average="weighted",
        zero_division=0
    )

    results.append({
        "Algorithm": name,
        "Accuracy": accuracy * 100,
        "Precision": precision * 100,
        "Recall": recall * 100,
        "F1 Score": f1 * 100
    })

    print(f"{name} Accuracy: {accuracy * 100:.2f}%")

# Step 7: Display comparison table
results_df = pd.DataFrame(results)

print("\nMACHINE LEARNING MODEL COMPARISON")
print(results_df.round(2).to_string(index=False))

# Step 8: Create reports folder
os.makedirs("reports", exist_ok=True)

# Step 9: Save comparison results
results_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

# Step 10: Create accuracy comparison graph
plt.figure(figsize=(9, 5))

plt.bar(
    results_df["Algorithm"],
    results_df["Accuracy"]
)

plt.title("Movie Genre Prediction - Model Accuracy")
plt.xlabel("Machine Learning Algorithm")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

plt.tight_layout()

plt.savefig("reports/model_comparison.png")
plt.show()

# Step 11: Find best algorithm
best_model = results_df.loc[
    results_df["Accuracy"].idxmax()
]

print("\nBEST PERFORMING ALGORITHM:")
print(best_model["Algorithm"])

print(
    "Accuracy:",
    round(best_model["Accuracy"], 2),
    "%"
)

print("\nModel comparison completed successfully!")
