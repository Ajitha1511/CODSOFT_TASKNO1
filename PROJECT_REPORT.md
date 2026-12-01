# MOVIE GENRE PREDICTION USING MACHINE LEARNING

## 1. ABSTRACT

The Movie Genre Prediction project is a machine learning application that predicts the genre of a movie based on its story description. The project uses Natural Language Processing (NLP) techniques to process textual data and extract meaningful features.

TF-IDF Vectorization is used to convert movie descriptions into numerical representations. Logistic Regression is used as the classification algorithm to predict movie genres.

A Streamlit web application is developed to allow users to enter a movie description and view the predicted genre and top three genre scores.

## 2. INTRODUCTION

Movies are available in different genres such as comedy, action, drama, horror, romance, and thriller. Identifying movie genres manually can take time.

Machine Learning provides an automated way to classify movies based on their descriptions.

This project develops a system that analyzes movie descriptions and predicts their genres.

## 3. OBJECTIVES

- To predict movie genres automatically.
- To apply Natural Language Processing techniques.
- To implement TF-IDF feature extraction.
- To train a Logistic Regression classification model.
- To develop a user-friendly web application.

## 4. EXISTING SYSTEM

Traditional movie genre classification often depends on manual categorization. This can require human effort and time.

## 5. PROPOSED SYSTEM

The proposed system uses Machine Learning to predict movie genres from textual descriptions.

The system consists of:
- Dataset collection
- Data preprocessing
- Feature extraction
- Model training
- Model evaluation
- Genre prediction through Streamlit

## 6. TECHNOLOGIES USED

- Programming Language: Python
- Machine Learning: Scikit-learn
- NLP: TF-IDF Vectorizer
- Algorithm: Logistic Regression
- Web Framework: Streamlit
- Data Processing: Pandas and NumPy
- Visualization: Matplotlib

## 7. METHODOLOGY

1. Collect the IMDb genre classification dataset.
2. Load and preprocess movie descriptions.
3. Convert text into numerical features using TF-IDF.
4. Split the dataset into training and testing sets.
5. Train the Logistic Regression model.
6. Evaluate model performance.
7. Save the trained model.
8. Build a Streamlit application for predictions.

## 8. RESULT

The trained model predicts movie genres from user-provided descriptions. The Streamlit application displays the predicted genre and the top three genre scores.

The actual model accuracy should be taken from the output of evaluate.py.

## 9. CONCLUSION

The Movie Genre Prediction system demonstrates the application of Machine Learning and Natural Language Processing in movie classification.

The project provides an automated and user-friendly method to predict movie genres based on textual descriptions.

## 10. FUTURE ENHANCEMENTS

- Improve prediction accuracy.
- Try other classification algorithms.
- Add movie title and poster information.
- Deploy the application online.
- Support multiple language descriptions.