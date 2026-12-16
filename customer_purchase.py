import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)
# Loading
df = pd.read_csv("ML_Internship_Customer_Behaviour_Dataset (1).csv")
print(df.head())
print("Dataset Shape:", df.shape)
print("Column Names:")
print(df.columns)
print("Dataset Information:")
df.info()
print("Statistical Summary:")
print(df.describe())
print("Missing Values:")
print(df.isnull().sum())
print("Duplicate Rows:", df.duplicated().sum())
df = df.drop_duplicates()
print("Dataset Shape After Cleaning:", df.shape)
sns.countplot(x="purchased", data=df)
plt.title("Customer Purchase Distribution")
plt.xlabel("Purchased (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")
plt.show()
plt.figure(figsize=(7,4))
sns.histplot(data=df, x="age", bins=20, kde=True)
plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")
plt.show()
plt.figure(figsize=(10,6))
sns.heatmap(
    df.select_dtypes(include="number").corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("Customer Behaviour Correlation Heatmap")
plt.show()
df["annual_income"] = df["annual_income"].fillna(
    df["annual_income"].median()
)

df["avg_session_duration_min"] = df["avg_session_duration_min"].fillna(
    df["avg_session_duration_min"].median()
)
df["gender"] = df["gender"].fillna(
    df["gender"].mode()[0]
)
print("Missing values after preprocessing:")
print(df.isnull().sum())
df = pd.get_dummies(df, columns=["gender"], dtype=int)
print("Dataset after encoding:")
print(df.head())
print("\nUpdated column names:")
print(df.columns)
# Separate input features and target variable
X = df.drop(columns=["purchased", "customer_id"])
y = df["purchased"]
# Display the shapes
print("Input Features Shape:", X.shape)
print("Target Variable Shape:", y.shape)
print("\nInput Features:")
print(X.head())
print("\nTarget Variable:")
print(y.head())
# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
# Display dataset sizes
print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)
print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)
# Scale the input features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Feature scaling completed!")
# Create Logistic Regression model
model = LogisticRegression(class_weight="balanced", max_iter=1000)
# Train the model
model.fit(X_train_scaled, y_train)
print("Logistic Regression model trained successfully!")
# Predict using testing data
y_pred = model.predict(X_test_scaled)
# Calculate prediction probabilities
y_prob = model.predict_proba(X_test_scaled)[:, 1]
# Evaluate model performance
print("\n--- Logistic Regression Evaluation ---")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("ROC-AUC Score:", roc_auc_score(y_test, y_prob))
# Create Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)
# Train the model
rf_model.fit(X_train, y_train)
print("\nRandom Forest model trained successfully!")
# Make predictions
rf_pred = rf_model.predict(X_test)
# Get purchase probabilities
rf_prob = rf_model.predict_proba(X_test)[:, 1]
# Evaluate Random Forest
print("\n--- Random Forest Evaluation ---")
print("Accuracy:", accuracy_score(y_test, rf_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_pred))
print("\nClassification Report:")
print(classification_report(y_test, rf_pred))
print("ROC-AUC Score:", roc_auc_score(y_test, rf_prob))

import matplotlib.pyplot as plt
import numpy as np

# Model comparison
models = ["Logistic Regression", "Random Forest"]

accuracy = [
    accuracy_score(y_test, y_pred),
    accuracy_score(y_test, rf_pred)
]

precision = [0.27, 0.34]
recall = [0.69, 0.31]
f1 = [0.39, 0.32]
x = np.arange(len(models))
width = 0.2
plt.figure(figsize=(10, 6))
plt.bar(x - 1.5*width, accuracy, width, label="Accuracy")
plt.bar(x - 0.5*width, precision, width, label="Precision")
plt.bar(x + 0.5*width, recall, width, label="Recall")
plt.bar(x + 1.5*width, f1, width, label="F1 Score")
plt.xlabel("Machine Learning Models")
plt.ylabel("Score")
plt.title("Model Performance Comparison")
plt.xticks(x, models)
plt.ylim(0, 1)
plt.legend()
plt.tight_layout()
plt.savefig("model_comparison.png")
plt.show()

# Feature importance from Random Forest
feature_importance = rf_model.feature_importances_

# Create a DataFrame
importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": feature_importance
})

# Sort features by importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)
print("\nFeature Importance:")
print(importance_df)
# Plot feature importance
plt.figure(figsize=(10, 6))
sns.barplot(
    data=importance_df,
    x="Importance",
    y="Feature"
)
plt.title("Customer Purchase - Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Customer Features")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()






