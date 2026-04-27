import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def evaluate_model(y_true, y_pred, model_name="SVM"):
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    print(f"--- {model_name} Performance ---")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print("-" * (len(model_name) + 20))
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}

def main():
    # 1. Load the dataset
    file_path = "/home/minato/Documents/i232548_Lab12/heart_v2.csv"
    df = pd.read_csv(file_path)
    print(f"Dataset loaded. Shape: {df.shape}")
    
    # 2. Preprocess the dataset
    X = df.drop('heart disease', axis=1)
    y = df['heart disease']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 3. Split the dataset (80:20)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    # 4. Initialize and Train the SVM classifier (Initial)
    print("\nTraining initial SVM classifier with default parameters...")
    svm_clf = SVC()
    svm_clf.fit(X_train, y_train)
    
    # 5. Predict and Evaluate
    y_pred = svm_clf.predict(X_test)
    evaluate_model(y_test, y_pred, "Initial SVC (default)")
    
    # 6. Experiment with different hyperparameters
    print("\nExperimenting with different hyperparameters...")
    
    experiments = [
        {"kernel": "linear", "C": 1.0},
        {"kernel": "poly", "degree": 3, "C": 1.0},
        {"kernel": "rbf", "C": 10, "gamma": "scale"},
        {"kernel": "rbf", "C": 0.1, "gamma": 0.1},
        {"kernel": "rbf", "C": 1.0, "gamma": 1.0}
    ]
    
    for i, config in enumerate(experiments):
        name = f"Exp {i+1}: {config}"
        clf = SVC(**config)
        clf.fit(X_train, y_train)
        y_pred_exp = clf.predict(X_test)
        evaluate_model(y_test, y_pred_exp, name)

if __name__ == "__main__":
    main()
