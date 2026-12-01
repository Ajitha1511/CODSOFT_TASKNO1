
import streamlit as st
import joblib
import os

st.set_page_config(
    page_title="Movie Genre Prediction",
    page_icon="🎬",
    layout="centered"
)

st.title("🎬 Movie Genre Prediction")
st.write("Predict the genre of a movie using Machine Learning.")

MODEL_PATH = "models/movie_genre_model.pkl"

if os.path.exists(MODEL_PATH):

    model = joblib.load(MODEL_PATH)

    description = st.text_area(
        "Enter Movie Description:",
        placeholder="Enter your movie story here..."
    )

    if st.button("Predict Genre"):

        if description.strip():

            probabilities = model.predict_proba([description])[0]
            classes = model.classes_

            # Sort genres by prediction probability
            results = sorted(
                zip(classes, probabilities),
                key=lambda x: x[1],
                reverse=True
            )

            st.success(f"Predicted Genre: {results[0][0]}")

            st.subheader("Top 3 Predicted Genres")

            for genre, probability in results[:3]:
                st.write(
                    f"{genre}: {probability * 100:.2f}%"
                )
                st.progress(float(probability))

            st.caption(
                "Percentages are model scores, not guaranteed probabilities of correctness."
            )

        else:
            st.warning("Please enter a movie description.")

else:
    st.error("Model not found. Run train_model.py first.")

        