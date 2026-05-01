# Personality Type Prediction (Big Five)

This project implements a machine learning system to predict dominant personality traits based on the **Big Five (OCEAN)** model: Openness, Conscientiousness, Extraversion, Agreeableness, and Neuroticism.

## 🚀 Overview
Predicting personality types is a key area in psychological research and organizational behavior. This repository contains a Python-based implementation that generates a simulated dataset of personality inventory scores, behavioral features, and demographic data to train and compare several machine learning models.

## 📊 Dataset Features
The model utilizes a combination of features to determine the dominant trait:
- **Inventory Scores**: Simulated responses to Big Five facet questions (5 facets per trait).
- **Behavioral Metrics**: Creativity scores, risk-taking, social activity, goal setting, empathy, emotional reactivity, and decision speed.
- **Demographics**: Age and gender.

## 🧠 Machine Learning Models
The project evaluates the following classification algorithms:
- **Random Forest**: For robust feature importance and handling non-linear relationships.
- **MLP Neural Network**: A multi-layer perceptron for capturing complex patterns.
- **K-Nearest Neighbors (KNN)**: For similarity-based classification.
- **Naive Bayes**: For a probabilistic baseline.

## 📈 Results
The system provides comprehensive evaluation metrics, including:
- **Cross-Validation Accuracy**
- **ROC-AUC Scores** (One-vs-Rest)
- **Confusion Matrices**
- **Feature Importance Analysis**

## 🛠️ Requirements
- Python 3.x
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

## 📂 Project Structure
- `personality_prediction.py`: Main script for data generation, EDA, preprocessing, model training, and evaluation.
- `personality_eda.png`: Exploratory Data Analysis visualizations.
- `personality_results.png`: Model performance comparison and evaluation plots.

## 📝 Usage
Run the main script to generate data, train models, and view results:
```bash
python personality_prediction.py
```

---
*Developed as a BSc Data Science - 2nd Year Project.*
