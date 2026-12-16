# Customer Purchase Behaviour Prediction

## Project Overview
This project uses machine learning to analyse customer data and predict whether a customer is likely to make a purchase.

## Dataset
- Total records after removing duplicates: 1,000
- Total features: 9
- Target variable: `purchased`

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Data Preprocessing
- Removed duplicate records.
- Handled missing numerical values using median.
- Handled missing gender values using mode.
- Applied One-Hot Encoding to the gender column.

## Machine Learning Models
1. Logistic Regression
2. Random Forest Classifier

## Model Results

| Model | Accuracy | ROC-AUC |
|---|---:|---:|
| Logistic Regression | 61% | 0.6614 |
| Random Forest | 77% | 0.5991 |

## Key Findings
- Annual income, average session duration, and age were among the most important features.
- Random Forest achieved higher accuracy.
- ROC-AUC results show that accuracy alone is not enough to evaluate model performance.

## Project Files
- `customer_purchase.ipynb` – Jupyter Notebook containing the analysis.
- `customer_purchase.py` – Python source code.
- `ML_Internship_Customer_Behaviour_Dataset (1).csv` – Dataset.
- `feature_importance.png` – Feature importance visualisation.
- `model_comparison.png` – Model comparison visualisation.
- `final_report.txt` – Project findings and report.

## How to Run
1. Clone this repository.
2. Install the required libraries:
   `pip install pandas numpy matplotlib seaborn scikit-learn jupyter`
3. Open the project folder in VS Code.
4. Run `customer_purchase.ipynb` using Jupyter Notebook.

## Conclusion
This project helped explore customer purchase patterns using data preprocessing, visualisation, and machine learning classification models.
