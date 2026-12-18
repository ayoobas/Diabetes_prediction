# 🩺 Diabetes Prediction Using Support Vector Machine (SVM)

A Machine Learning-based Diabetes Prediction System developed using Python and Support Vector Machine (SVM) for binary classification of diabetes outcomes based on medical and health-related attributes.

The project implements RandomOverSampler to address class imbalance and StandardScaler for feature standardization, preparing the dataset for effective model training and prediction.

This project demonstrates the practical application of machine learning, data preprocessing, imbalanced data handling, classification algorithms, and predictive analytics in healthcare.

## 🚀 Features

- Diabetes prediction using machine learning
- Binary classification using Support Vector Machine (SVM)
- Data cleaning and preprocessing
- Exploratory Data Analysis (EDA)
- Class imbalance handling using RandomOverSampler
- Feature standardization using StandardScaler
- Training and testing dataset preparation
- Machine learning model training
- Model performance evaluation
- Healthcare predictive analytics

## 🎯 Project Objectives

- Develop a machine learning model for diabetes prediction.
- Analyze medical attributes associated with diabetes.
- Address class imbalance using RandomOverSampler.
- Standardize numerical features using StandardScaler.
- Implement Support Vector Machine for binary classification.
- Evaluate model performance using classification metrics.
- Demonstrate the application of machine learning in healthcare predictive analytics.

## 🏗️ Technologies Used

| Technology             | Purpose                                |
| ---------------------- | -------------------------------------- |
| Python                 | Machine learning and programming       |
| Pandas                 | Data manipulation and preprocessing    |
| NumPy                  | Numerical and statistical computations |
| Scikit-learn           | Machine learning model development     |
| Imbalanced-learn       | Handling imbalanced datasets           |
| RandomOverSampler      | Minority class oversampling            |
| StandardScaler         | Feature standardization                |
| Support Vector Machine | Binary classification                  |
| Git                    | Version control                        |
| GitHub                 | Source code management                 |

## 📂 Dataset Description

The project utilizes medical data containing health-related attributes for diabetes prediction.

A typical diabetes prediction dataset contains the following features:

| Feature                  | Description                           |
| ------------------------ | ------------------------------------- |
| Pregnancies              | Number of pregnancies                 |
| Glucose                  | Blood glucose concentration           |
| BloodPressure            | Diastolic blood pressure              |
| SkinThickness            | Skinfold thickness                    |
| Insulin                  | Blood insulin level                   |
| BMI                      | Body Mass Index                       |
| DiabetesPedigreeFunction | Indicator of hereditary diabetes risk |
| Age                      | Age of the individual                 |
| Outcome                  | Diabetes classification target        |

### Target Variable

| Outcome | Description                 |
| ------- | --------------------------- |
| 0       | Non-diabetic classification |
| 1       | Diabetic classification     |

## 🧹 Data Cleaning and Preprocessing

Data preprocessing prepares the dataset for machine learning model development.

Typical preprocessing activities include:

- Loading and inspecting the dataset
- Identifying missing values
- Identifying duplicate records
- Examining statistical properties
- Identifying invalid medical measurements
- Analyzing target class distribution
- Separating independent and dependent variables
- Splitting the dataset into training and testing sets
- Feature standardization
- Class imbalance handling

### Example Dataset Preparation

```python
import pandas as pd
import numpy as np

df = pd.read_csv("diabetes.csv")

print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())

X = df.drop("Outcome", axis=1)
y = df["Outcome"]
```

## ⚖️ Handling Class Imbalance Using RandomOverSampler

Medical datasets may contain an unequal distribution of target classes, which can cause a machine learning model to become biased toward the majority class.

RandomOverSampler from the Imbalanced-learn library is used to address this challenge by randomly duplicating minority-class observations within the training dataset.

### Benefits of RandomOverSampler

- Balances the training dataset.
- Reduces majority-class dominance.
- Increases minority-class representation.
- Supports learning patterns associated with the minority class.
- May improve minority-class recall.

### Example Implementation

```python
from imblearn.over_sampling import RandomOverSampler

ros = RandomOverSampler(random_state=42)

X_resampled, y_resampled = ros.fit_resample(
    X_train,
    y_train
)

print(y_resampled.value_counts())
```

Oversampling is applied only to the training dataset to prevent data leakage and preserve the integrity of model evaluation.

## 📏 Feature Standardization Using StandardScaler

StandardScaler is used to transform numerical features to a comparable scale with a mean of zero and a standard deviation of one for nonconstant training features.

Feature standardization is particularly important for Support Vector Machine because features with significantly different numerical ranges can disproportionately influence the model.

### Standardization Formula

```text
z = (x - μ) / σ
```

Where:

- `z` represents the standardized value.
- `x` represents the original feature value.
- `μ` represents the training feature mean.
- `σ` represents the training feature standard deviation.

### Example Implementation

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)
```

The scaler is fitted exclusively on the training dataset and subsequently used to transform the testing dataset.

### Benefits of StandardScaler

- Places numerical features on a comparable scale.
- Reduces the influence of large-magnitude features.
- Supports effective SVM model training.
- Improves numerical consistency.
- Supports distance-based machine learning calculations.

## 🤖 Support Vector Machine (SVM)

Support Vector Machine is a supervised machine learning algorithm used for classification and regression problems.

For this project, SVM is utilized for binary classification to predict whether an individual belongs to the diabetic or non-diabetic class based on the supplied medical attributes.

The algorithm identifies a decision boundary that maximizes the margin between classes. Kernel functions can also be used to capture nonlinear relationships within the dataset.

### Advantages of Support Vector Machine

- Effective for binary classification problems
- Supports linear and nonlinear classification
- Suitable for multidimensional datasets
- Capable of identifying complex decision boundaries
- Supports regularization to control model complexity

### Example Model Implementation

```python
from sklearn.svm import SVC

model = SVC(
    kernel="rbf",
    C=1.0,
    random_state=42
)

model.fit(X_resampled, y_resampled)
```

In this example, `X_resampled` should contain standardized and oversampled training features.

## 🔄 Machine Learning Pipeline

An Imbalanced-learn pipeline can combine feature standardization, random oversampling, and SVM classification into a unified machine learning workflow.

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create machine learning pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("oversampler", RandomOverSampler(random_state=42)),
    ("classifier", SVC(kernel="rbf", C=1.0))
])

# Train the model
pipeline.fit(X_train, y_train)

# Generate predictions
y_pred = pipeline.predict(X_test)
```

### Benefits of the Machine Learning Pipeline

- Automates preprocessing and model training.
- Reduces the risk of data leakage.
- Ensures consistent feature transformation.
- Simplifies model development and prediction.
- Improves code organization and maintainability.
- Supports reproducible machine learning workflows.

## 📊 Model Performance Evaluation

The Support Vector Machine model can be evaluated using several classification metrics to determine its predictive performance.

| Evaluation Metric | Description                                              |
| ----------------- | -------------------------------------------------------- |
| Accuracy          | Percentage of correctly classified observations          |
| Precision         | Proportion of positive predictions that are correct      |
| Recall            | Proportion of actual positive cases correctly identified |
| F1-Score          | Harmonic mean of precision and recall                    |
| Specificity       | Proportion of actual negative cases correctly identified |
| Confusion Matrix  | Distribution of correct and incorrect classifications    |
| ROC-AUC           | Ability of the model to distinguish between classes      |

### Example Model Evaluation

```python
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

print("Accuracy:", accuracy_score(y_test, y_pred))

print("Precision:", precision_score(y_test, y_pred))

print("Recall:", recall_score(y_test, y_pred))

print("F1-Score:", f1_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nROC-AUC:")
print(
    roc_auc_score(
        y_test,
        pipeline.decision_function(X_test)
    )
)
```

Recall is particularly relevant in healthcare classification because it measures the proportion of positive cases correctly identified by the model. However, other evaluation metrics must also be considered to understand overall performance.

## 📋 Confusion Matrix

The confusion matrix provides a detailed breakdown of model classification results.

| Classification      | Description                                          |
| ------------------- | ---------------------------------------------------- |
| True Positive (TP)  | Diabetic case correctly classified                   |
| True Negative (TN)  | Non-diabetic case correctly classified               |
| False Positive (FP) | Non-diabetic case incorrectly classified as diabetic |
| False Negative (FN) | Diabetic case incorrectly classified as non-diabetic |

## 🏛️ System Architecture

```text
             Diabetes Dataset
                    │
                    ▼
             Data Collection
                    │
                    ▼
       Data Cleaning and Inspection
                    │
                    ▼
       Exploratory Data Analysis
                    │
                    ▼
          Train-Test Splitting
                    │
          ┌─────────┴─────────┐
          ▼                   ▼
     Training Data       Testing Data
          │                   │
          ▼                   │
    StandardScaler            │
          │                   │
          ▼                   │
  RandomOverSampler           │
          │                   │
          ▼                   │
    SVM Model Training        │
          │                   │
          │                   ▼
          │           Feature Scaling
          │          (Training Scaler)
          │                   │
          └─────────┬─────────┘
                    ▼
             Model Prediction
                    │
                    ▼
          Performance Evaluation
                    │
                    ▼
        Diabetes Classification
```

## 📁 Project Structure

Illustrative project structure:

```text
diabetes_prediction/
│
├── data/
│   └── diabetes.csv
│
├── notebooks/
│   └── diabetes_prediction.ipynb
│
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Configuration

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/diabetes_prediction.git

cd diabetes_prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv env
```

Activate the environment on Windows:

```bash
env\Scripts\activate
```

On Linux/macOS:

```bash
source env/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Alternatively, install the required machine learning libraries:

```bash
pip install pandas numpy scikit-learn imbalanced-learn
```

### 4. Install Jupyter Notebook

If the project uses Jupyter Notebook:

```bash
pip install notebook
```

### 5. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the diabetes prediction notebook and execute the cells sequentially.

## 🔄 Project Workflow

1. Collect and load the diabetes dataset.
2. Examine the dataset structure and statistical properties.
3. Clean and preprocess the dataset.
4. Analyze the distribution of the target variable.
5. Separate independent features and the target variable.
6. Split the dataset into training and testing sets.
7. Standardize numerical features using StandardScaler.
8. Apply RandomOverSampler to the training dataset.
9. Train the Support Vector Machine classification model.
10. Generate predictions using the testing dataset.
11. Evaluate model performance using classification metrics.
12. Analyze the classification results.

## 📈 Healthcare and Technical Benefits

- Supports research into diabetes risk identification.
- Demonstrates machine learning applications in healthcare.
- Addresses imbalanced medical datasets.
- Supports consistent numerical feature processing.
- Provides a foundation for healthcare predictive analytics.
- Demonstrates supervised machine learning classification.
- Supports data-driven healthcare research.
- Provides a reusable approach to binary classification problems.

## 🏆 Project Achievements

- Developed a machine learning-based diabetes prediction model.
- Implemented Support Vector Machine for binary classification.
- Applied RandomOverSampler to address class imbalance.
- Utilized StandardScaler for numerical feature standardization.
- Demonstrated practical machine learning preprocessing techniques.
- Established a foundation for healthcare predictive analytics.
- Demonstrated the application of supervised machine learning in medical data analysis.

## 🌍 Potential Use Cases

- Healthcare predictive analytics
- Diabetes risk assessment research
- Medical data analysis
- Healthcare machine learning research
- Clinical decision-support research
- Preventive healthcare research
- Educational machine learning projects
- Medical classification system development

##

**AI/ML Engineer & Django Developer**

Specializing in Python, Data Analysis, Machine Learning, Deep Learning, Django, Django REST Framework, FastAPI, Agentic AI, intelligent automation, Docker, and AWS cloud deployment.

**GitHub:** [https://github.com/ayoobas](https://github.com/ayoobas)

## 📌 Conclusion

The Diabetes Prediction System demonstrates the practical application of Support Vector Machine, RandomOverSampler, and StandardScaler in developing a machine learning-based healthcare classification model.

By combining class imbalance handling, feature standardization, and supervised machine learning, the project establishes a structured approach to diabetes prediction and provides a foundation for healthcare predictive analytics and intelligent medical classification research.

