# Heart Disease Prediction using Decision Tree Classification

An end-to-end machine learning project that utilizes a Decision Tree algorithm to classify the presence or absence of heart disease in patients based on a variety of clinical attributes.

## Overview

This project explores the application of non-parametric supervised learning for medical diagnosis. Using the Heart Disease dataset, we build a hierarchical decision structure that evaluates patient features such as chest pain type, cholesterol levels, and maximum heart rate achieved. The project emphasizes model optimization through hyperparameter tuning to ensure the best possible diagnostic accuracy.

## Dataset

- **Source:** Heart Disease dataset (`20_heart.csv`).
- **Key columns:**
  - `age`: Age of the patient.
  - `sex`: Gender (1 = male; 0 = female).
  - `cp`: Chest pain type (4 values).
  - `trestbps`: Resting blood pressure.
  - `chol`: Serum cholestoral in mg/dl.
  - `fbs`: Fasting blood sugar > 120 mg/dl.
  - `thalach`: Maximum heart rate achieved.
  - `exang`: Exercise induced angina.
  - `target`: Heart disease presence (1 = Yes, 0 = No).

## Objectives

- Implement a **Decision Tree Classifier** for binary classification.
- Conduct **Exploratory Data Analysis (EDA)** to identify key health indicators related to heart disease.
- Address model **Overfitting** by comparing a baseline model with a pruned/tuned version.
- Utilize **RandomizedSearchCV** for hyperparameter optimization (tuning `max_depth`, `min_samples_leaf`, etc.).
- Evaluate the model using **Accuracy Score** and **Confusion Matrix**.

## Methods and Analysis

The notebook follows a detailed machine learning workflow:

- **Data Inspection and Cleaning**
  - Checking for null values and verifying the balance of the target classes.
  - Separating independent features ($X$) from the target variable ($y$).

- **Baseline Model Building**
  - Initial training of a `DecisionTreeClassifier` with default parameters.
  - Evaluating initial accuracy on the test set.

- **Hyperparameter Tuning**
  - Defining a parameter grid including `criterion` (Gini vs. Entropy), `max_depth`, `min_samples_split`, and `min_samples_leaf`.
  - Using **RandomizedSearchCV** to find the `best_estimator_`.
  - Result: Achieved a refined model with optimized parameters (e.g., `max_depth=8`, `min_samples_leaf=9`).



- **Model Evaluation**
  - Comparing the performance of the default model against the tuned model.
  - Analyzing the Confusion Matrix to understand the model's diagnostic precision.



## Tech Stack

- **Language:** Python 3
- **Libraries:**
  - `pandas` and `numpy`: Data manipulation.
  - `matplotlib` and `seaborn`: Data visualization.
  - `scikit-learn`: Decision Tree modeling, hyperparameter tuning, and performance metrics.
- **Environment:** Jupyter / Google Colab

## How to Run

1. **Clone this repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/heart-disease-decision-tree.git
   cd heart-disease-decision-tree

2. *Create and activate a virtual environment (optional but recommended):*
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate

3. *Install dependencies:*
   pip install pandas numpy seaborn matplotlib scikit-learn

4. Ensure the dataset is present: Place 20_heart.csv in the root folder.
   
5. *Open the notebook:*
   jupyter notebook 20_Decision_Tree_Handson.ipynb
