# 🚢 Titanic – Machine Learning from Disaster | Kaggle

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Field-Machine%20Learning-orange)
![Scikit Learn](https://img.shields.io/badge/Library-Scikit--Learn-F7931E?logo=scikitlearn)
![Pandas](https://img.shields.io/badge/Data-Pandas-150458?logo=pandas)
![Kaggle](https://img.shields.io/badge/Platform-Kaggle-20BEFF?logo=kaggle)
![Status](https://img.shields.io/badge/Project-Classification-brightgreen)

**Key Skills:** Python | Machine Learning | Exploratory Data Analysis | Data Preprocessing | Feature Engineering | Classification | Model Evaluation | Kaggle

## 📌 Project Overview

This project is based on the famous **Titanic: Machine Learning from Disaster** competition hosted on Kaggle.

The objective is to develop a machine learning classification model that predicts whether a passenger survived the Titanic disaster using passenger-related information such as age, gender, passenger class, ticket fare, family details, and embarkation port.

This is a popular beginner-friendly machine learning challenge that provides practical experience with the complete machine learning workflow, from understanding raw data to generating predictions for unseen records.

**Main Goal:** Predict the survival status of passengers using historical passenger data.

## 🎯 Problem Statement

The Titanic disaster provides a historical dataset containing information about passengers who were onboard.

The challenge is to identify patterns in passenger characteristics and build a predictive model that estimates the probability of survival.

The target variable is:

- `Survived = 0` → Passenger did not survive.
- `Survived = 1` → Passenger survived.

This is a **Binary Classification Problem** because the model predicts one of two possible outcomes.

## 📊 Dataset Description

The competition provides two primary datasets:

| Dataset | Description |
|---|---|
| `train.csv` | Passenger records with known survival outcomes |
| `test.csv` | Passenger records for which survival must be predicted |

The original Kaggle competition training dataset contains 891 records, while the test dataset contains 418 records.

### Important Dataset Features

| Feature | Description |
|---|---|
| PassengerId | Unique passenger identifier |
| Survived | Survival status (target variable) |
| Pclass | Passenger ticket class |
| Name | Passenger name |
| Sex | Passenger gender |
| Age | Passenger age |
| SibSp | Number of siblings or spouses aboard |
| Parch | Number of parents or children aboard |
| Ticket | Ticket identification number |
| Fare | Passenger ticket fare |
| Cabin | Cabin identification |
| Embarked | Port of embarkation |

### Target Variable

The target column is `Survived`.

It contains two classes:

- 0 – Not Survived
- 1 – Survived

## 🔄 Machine Learning Workflow

The project follows a structured machine learning pipeline:

```text
       Problem Understanding
                |
                v
        Data Collection
                |
                v
         Data Loading
                |
                v
     Exploratory Data Analysis
                |
                v
      Data Preprocessing
                |
                v
       Feature Engineering
                |
                v
      Input / Target Split
                |
                v
        Train-Test Split
                |
                v
        Model Building
                |
                v
       Model Evaluation
                |
                v
      Prediction on Test Data
                |
                v
       Kaggle Submission
```

## 🔍 1. Exploratory Data Analysis (EDA)

Exploratory Data Analysis is the process of examining and understanding a dataset before building a machine learning model.

It helps identify patterns, distributions, relationships, missing values, and unusual observations.

### Important EDA Activities

**Dataset Inspection**

```python
df.head()
df.tail()
df.shape
df.info()
df.describe()
```

**Missing Value Analysis**

```python
df.isnull().sum()
```

**Duplicate Analysis**

```python
df.duplicated().sum()
```

**Target Distribution**

```python
df["Survived"].value_counts()
```

### Data Visualization

Useful visualizations for Titanic analysis include:

- Survival distribution
- Survival by gender
- Survival by passenger class
- Age distribution
- Fare distribution
- Survival by embarkation port
- Correlation heatmap

Example:

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(data=df, x="Survived")
plt.title("Passenger Survival Distribution")
plt.show()
```

### Important Questions Explored

- Did survival rates differ by gender?
- Did passenger class influence survival?
- How did age relate to survival?
- Did family size provide useful predictive information?
- Were ticket fares associated with survival?

## 🧹 2. Data Preprocessing

Data preprocessing transforms raw data into a suitable format for machine learning algorithms.

### Handling Missing Values

Missing values can affect model training and prediction quality.

Common strategies:

- Mean imputation – replace missing numerical values with the mean.
- Median imputation – replace missing numerical values with the median.
- Mode imputation – replace missing categorical values with the most frequent category.
- Advanced imputation – estimate missing values using other features.

Example:

```python
df["Age"] = df["Age"].fillna(df["Age"].median())

df["Embarked"] = df["Embarked"].fillna(
    df["Embarked"].mode()[0]
)
```

### Handling Categorical Variables

Machine learning algorithms generally require numerical inputs.

Categorical encoding converts text categories into numerical representations.

Common techniques:

**Label Encoding:** Assigns integer values to categories.

**One-Hot Encoding:** Creates separate binary columns for categories.

Example:

```python
df = pd.get_dummies(
    df,
    columns=["Sex", "Embarked"],
    drop_first=True
)
```

### Feature Scaling

Feature scaling transforms numerical variables into comparable ranges.

Common techniques:

- StandardScaler
- MinMaxScaler
- RobustScaler

Example:

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

Important: Fit the scaler on training data only, then use the fitted scaler to transform test data to avoid data leakage.

## ⚙️ 3. Feature Engineering

Feature engineering involves creating or transforming features to improve the information available to a machine learning model.

Potential Titanic features include:

| Feature | Description |
|---|---|
| FamilySize | Total number of family members onboard, including the passenger |
| IsAlone | Indicates whether a passenger travelled alone |
| Title | Extracted title from passenger name |
| FarePerPerson | Fare divided by family size |
| AgeGroup | Age converted into meaningful groups |

Example:

```python
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
```

Feature engineering can help a model capture useful relationships that are not immediately represented by the original columns.

## 🎯 4. Separating Input and Output Features

The dataset is divided into:

- **X:** Independent variables or input features.
- **y:** Dependent variable or target.

Example:

```python
X = df.drop("Survived", axis=1)

y = df["Survived"]
```

The model learns the relationship between X and y during training.

## ✂️ 5. Train-Test Split

Train-test splitting separates the available labeled data into two parts.

- Training data: Used to train the model.
- Testing data: Used to evaluate performance on unseen records.

Example:

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

## 🤖 6. Model Building

Since the target variable contains two classes, classification algorithms can be used.

### Logistic Regression

Logistic Regression predicts the probability of a binary outcome using the logistic function.

\[
P(y=1)=\frac{1}{1+e^{-z}}
\]

It is commonly used as a baseline classification algorithm.

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
```

### Decision Tree Classifier

A Decision Tree learns decision rules by splitting data based on feature values.

It is easy to interpret and can model nonlinear relationships.

```python
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)
```

### Random Forest Classifier

Random Forest combines multiple decision trees and aggregates their predictions.

It generally improves stability compared with an individual decision tree.

```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)
```

### K-Nearest Neighbors (KNN)

KNN predicts a class using the labels of nearby training observations.

It is a distance-based classification algorithm, so feature scaling is important.

```python
from sklearn.neighbors import KNeighborsClassifier

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)
```

### Support Vector Machine (SVM)

SVM identifies a decision boundary that separates different classes while maximizing the margin between them.

It can also model nonlinear decision boundaries using kernels.

```python
from sklearn.svm import SVC

model = SVC(kernel="rbf")
model.fit(X_train, y_train)
```

## 📏 7. Model Evaluation

Model evaluation measures how well a classification model performs.

### Accuracy

Accuracy represents the proportion of correctly classified observations.

\[
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
\]

### Precision

Precision measures how many predicted positive cases were actually positive.

\[
Precision=\frac{TP}{TP+FP}
\]

### Recall

Recall measures how many actual positive cases were correctly identified.

\[
Recall=\frac{TP}{TP+FN}
\]

### F1-Score

F1-score is the harmonic mean of precision and recall.

\[
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
\]

### Confusion Matrix

A confusion matrix compares actual and predicted classes.

```python
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
```

## 🏁 8. Prediction and Kaggle Submission

After training and evaluating the model, predictions can be generated for the competition test dataset.

The expected submission format contains two columns:

| Column | Description |
|---|---|
| PassengerId | Passenger identifier |
| Survived | Predicted survival class |

Example:

```python
predictions = model.predict(test_data)

submission = pd.DataFrame({
    "PassengerId": test_passenger_ids,
    "Survived": predictions
})

submission.to_csv("submission.csv", index=False)
```

The generated CSV file can be uploaded to the Kaggle competition submission page.

## 🛠️ Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Jupyter Notebook | Interactive development |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning algorithms and evaluation |
| Kaggle | Dataset and competition platform |

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Bhuvaneshwari244/Titanic---Machine-Learning-from-Disaster---kaggle.git
```

### 2. Navigate to the Project

```bash
cd Titanic---Machine-Learning-from-Disaster---kaggle
```

### 3. Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the Titanic notebook and execute the cells sequentially.

## 📚 Key Machine Learning Concepts

| Concept | What It Means |
|---|---|
| Supervised Learning | Learning from labeled examples |
| Classification | Predicting categorical outcomes |
| EDA | Understanding dataset patterns |
| Imputation | Handling missing values |
| Encoding | Converting categories into numbers |
| Feature Engineering | Creating useful model inputs |
| Train-Test Split | Separating training and evaluation data |
| Overfitting | Learning training data too closely |
| Underfitting | Failing to learn important patterns |
| Cross-Validation | Evaluating performance across multiple data splits |
| Generalization | Performing well on unseen data |

## 📈 Learning Outcomes

Through this project, I strengthened my understanding of:

- End-to-end machine learning workflow.
- Exploratory data analysis and visualization.
- Missing value treatment.
- Categorical data encoding.
- Feature engineering and selection.
- Binary classification algorithms.
- Model training and evaluation.
- Generating predictions for unseen data.
- Preparing Kaggle competition submissions.

## 🙏 Acknowledgement

I would like to thank **Kaggle** for providing the Titanic: Machine Learning from Disaster competition and dataset, which offers an excellent opportunity to practice practical machine learning concepts.

## 👩‍💻 Author

**Bhuvaneshwari Rebba**

GitHub: [Bhuvaneshwari244](https://github.com/Bhuvaneshwari244)

---

⭐ If you find this project useful, feel free to explore the repository and learn more about machine learning!
