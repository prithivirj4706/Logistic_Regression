import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Loading dataset
df = pd.read_csv("framingham_heart_disease.csv")

# Data Cleaning
df = df.drop(['education'], axis=1)

# Impute missing values
cigsPerDay_mean = round(df["cigsPerDay"].mean())
BPMeds_mean = round(df["BPMeds"].mean())
totChol_mean = round(df["totChol"].mean())
BMI_mean = round(df["BMI"].mean())
heartRate_mean = round(df["heartRate"].mean())
glucose_mean = round(df["glucose"].mean())

df['cigsPerDay'].fillna(cigsPerDay_mean, inplace=True)
df['BPMeds'].fillna(BPMeds_mean, inplace=True)
df['totChol'].fillna(totChol_mean, inplace=True)
df['BMI'].fillna(BMI_mean, inplace=True)
df['heartRate'].fillna(heartRate_mean, inplace=True)
df['glucose'].fillna(glucose_mean, inplace=True)

# Splitting data
X = df.drop('TenYearCHD', axis=1)
y = df['TenYearCHD']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# Training
Classifier = LogisticRegression(max_iter=1000)
# Train the Logistic Regression Model
Classifier.fit(X_train, y_train)

# accuracy on training data
X_train_prediction = Classifier.predict(X_train)
training_data_accuracy = accuracy_score(X_train_prediction, y_train)
print('Accuracy on Training data : ', training_data_accuracy)

# accuracy on test data
X_test_prediction = Classifier.predict(X_test)
test_data_accuracy = accuracy_score(X_test_prediction, y_test)
print('Accuracy on Test data : ', test_data_accuracy)

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, X_test_prediction))

# Confusion matrix
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, X_test_prediction)
print(cm)
