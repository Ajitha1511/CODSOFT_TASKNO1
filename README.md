
# Movie Genre Prediction Using Machine Learning

## 1. Project Overview
This project predicts the genre of a movie based on its story description using Machine Learning techniques.

## 2. Objectives
- To classify movies into different genres.
- To apply Natural Language Processing (NLP).
- To train a machine learning classification model.
- To develop a simple web application for genre prediction.

## 3. Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- Streamlit
- Matplotlib
- Joblib

## 4. Dataset
Dataset: Genre Classification Dataset IMDb (Kaggle)

The dataset contains movie IDs, titles, genres, and descriptions.

## 5. Machine Learning Algorithm
TF-IDF is used to convert movie descriptions into numerical features.

Logistic Regression is used to classify the movie descriptions into genres.

## 6. Project Modules
1. Dataset Loading
2. Data Preprocessing
3. Feature Extraction
4. Model Training
5. Model Evaluation
6. Movie Genre Prediction Application

## 7. How to Run the Project

Install the required libraries:

pip install pandas numpy scikit-learn matplotlib seaborn joblib streamlit

Train the model:

python train_model.py

Evaluate the model:

python evaluate.py

Run the application:

streamlit run app.py

## 8. Project Output
The application accepts a movie description and displays:
- Predicted movie genre
- Top 3 predicted genres
- Model prediction scores

## 9. Conclusion
This project demonstrates how Machine Learning and Natural Language Processing can be used to predict movie genres from textual descriptions.
