import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pickle

def train_model():
    # loading dataset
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

    # Splitting
    X = df.drop('TenYearCHD', axis=1)
    y = df['TenYearCHD']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    # Train
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # Save model
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    # Save feature names / data info as data.pkl
    with open('data.pkl', 'wb') as f:
        pickle.dump(X.columns.tolist(), f)
    
    return model, X.columns.tolist()

if __name__ == "__main__":
    train_model()
    print("Model trained. Generated model.pkl and data.pkl")
