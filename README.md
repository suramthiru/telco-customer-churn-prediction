# telco-customer-churn-prediction
Telco customer churn prediction using 9 ML models and 9 ANN architectures (TensorFlow/Keras), with EDA, preprocessing and evaluation on F1-score and recall.


# Telco Customer Churn Prediction using Classification

A binary classification project that predicts whether a telecom customer will leave the company (Churn: Yes/No), built as a UNP Education practical project.

## Dataset
- Telco customer churn dataset: 7,043 records, 21 columns (demographics, services, contract and billing details)
- Target variable: `Churn` (Yes = customer left, No = customer stayed)
- Class imbalance: 73.5% No and 26.5% Yes

## Workflow
1. Problem statement and dataset understanding
2. Exploratory Data Analysis (count plots, pie chart, histogram, box plots, stacked bar chart, correlation heatmap)
3. Data preprocessing
   - Dropped the `customerID` column
   - Removed 11 rows with missing `TotalCharges` and 22 duplicate rows (7,010 records remain)
   - Checked outliers with box plots and the IQR method (none needing treatment)
   - One-hot encoding of 15 categorical columns (30 input features)
4. Trained and compared 9 ML models on 4 train-test splits (80:20, 75:25, 70:30, 60:40): 36 experiments
5. Built and compared 9 ANN architectures on the same 4 splits: 36 experiments
6. Evaluated with accuracy, precision, recall, F1-score, classification reports and confusion matrices. F1-score on the churn class was the main metric because of class imbalance.

## Models
**Machine Learning:** Logistic Regression, Decision Tree, Random Forest, SVM, KNN, Naive Bayes, Gradient Boosting, AdaBoost, XGBoost

**ANN (TensorFlow/Keras):** 9 architectures with 1 to 3 hidden layers, 16 to 128 neurons, Adam / SGD / RMSprop optimizers and 50 to 150 epochs

## Results
| Model | Split | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|---|
| **ANN 1** (1 hidden layer, 16 neurons, Adam, 50 epochs) | 60:40 | 78.64% | 57.98% | 70.39% | **63.59%** |
| Logistic Regression (best classical ML model) | 70:30 | 81.60% | 68.81% | 55.83% | 61.65% |

- **Best overall model:** ANN 1 at 60:40, with the highest F1-score and churn recall.
- Naive Bayes had the highest recall among classical models (88.14%) but lower precision and accuracy.
- SVM and the two SGD-based ANNs failed to predict the churn class.

## Tech Stack
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-Learn, XGBoost, TensorFlow/Keras

## How to Run
1. Open the notebook in Google Colab or Jupyter Notebook.
2. Upload the dataset CSV when the upload cell asks for it.
3. Run all cells in order (Runtime → Run all).

## Author
Thirumaleshwar Reddy Suram | [LinkedIn](https://www.linkedin.com/in/thirumaleshwar-reddy-suram-6412122a1)
