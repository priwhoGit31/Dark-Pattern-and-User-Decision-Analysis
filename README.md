# Dark Pattern and User Decision Analysis in E-Commerce Using AI

## Project Overview

Dark patterns are deceptive design techniques used by e-commerce platforms to influence customer decisions and encourage purchases through misleading information or manipulative interfaces.

This project focuses on identifying potential dark patterns in e-commerce platforms by analysing product pricing information and customer reviews. It uses machine learning, sentiment analysis, and feature engineering to identify suspicious pricing behaviour and potentially manipulated customer feedback.

The system combines price-based analysis and review-based analysis to provide insights into potentially misleading e-commerce practices.

## Objectives

- Identify suspicious pricing patterns and possible price manipulation.
- Analyse customer reviews to detect potentially misleading or unnatural review behaviour.
- Apply sentiment analysis to understand the relationship between customer ratings and review content.
- Use machine learning techniques to classify suspicious patterns.
- Combine pricing and review analysis to support more informed purchasing decisions.

## Technologies Used

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn
- **Data Processing:** Pandas, NumPy
- **Natural Language Processing:** VADER Sentiment Analysis
- **Feature Extraction:** CountVectorizer
- **Models:** Random Forest Classifier, Gradient Boosting Classifier, Voting Classifier
- **Model Persistence:** Joblib, Pickle
- **Application Interface:** Streamlit

## Project Modules

### 1. Price Analysis (`price.py`)

This module focuses on identifying potentially misleading pricing patterns.

Key operations include:
- Feature engineering from product pricing information.
- Calculation of price manipulation scores.
- Analysis of rating discrepancies and other suspicious indicators.
- Rule-based labelling for training data.
- Training a Random Forest classification model.
- Predicting potential dark patterns and generating confidence scores.

### 2. Customer Review Analysis (`rating.py`)

This module analyses customer reviews to identify potentially suspicious review patterns.

It extracts features such as:
- Average customer rating.
- Rating distribution and standard deviation.
- Review length.
- Sentiment scores.
- Similarity between customer reviews.
- Suspicious keyword patterns.
- Vocabulary richness.
- Rating and review-text consistency.

VADER is used for sentiment analysis, while CountVectorizer helps analyse textual similarity.

A Voting Classifier combining Random Forest and Gradient Boosting is used for classification.

### 3. Ensemble Analysis (`ensemble.py`)

This module explores combining the
