
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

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

# Step 4: Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Step 5: Create the machine learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_features=50000
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# Step 6: Train the model
print("Training movie genre prediction model...")
model.fit(X_train, y_train)

# Step 7: Test the model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

# Step 8: Save the trained model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/movie_genre_model.pkl")

print("\nModel saved successfully!")
