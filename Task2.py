import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

def extract_features(base_dir, list_file):
    """
    1. Load and Preprocess: 
    Extracts features (Mean and Std Dev of RGB) from images listed in a text file.
    """
    with open(os.path.join(base_dir, list_file), 'r') as f:
        lines = f.read().replace('\r', '\n').split('\n')
    
    X, y = [], []
    for line in lines:
        parts = line.strip().rsplit(' ', 1)
        if len(parts) != 2: continue
        path, label = parts[0], int(parts[1])
        
        img = cv2.imread(os.path.join(base_dir, path))
        if img is None: continue
        
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Feature Extraction: Mean and Std Dev for R, G, B channels
        mean_rgb = np.mean(img, axis=(0, 1))
        std_rgb = np.std(img, axis=(0, 1))
        
        X.append([mean_rgb[0], std_rgb[0], mean_rgb[1], std_rgb[1], mean_rgb[2], std_rgb[2]])
        y.append(label)
        
    return np.array(X), np.array(y)

def main():
    # Setup paths
    base_dir = "/home/minato/Documents/i232548_Lab12/ColorClassification"
    label_map = {0:'Black', 1:'Blue', 2:'Brown', 3:'Green', 4:'Orange', 5:'Red', 6:'Violet', 7:'White', 8:'Yellow'}
    all_labels = sorted(label_map.keys())
    all_names = [label_map[l] for l in all_labels]
    
    # 1. Load and Preprocess the dataset
    print("Step 1: Loading and preprocessing dataset...")
    X_train, y_train = extract_features(base_dir, "images.txt")
    X_test, y_test = extract_features(base_dir, "timages.txt")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 2. Train a Support Vector Machine (SVM) classifier
    print("Step 2: Training SVM classifier...")
    svm_clf = SVC(kernel='rbf', C=10.0, gamma='scale')
    svm_clf.fit(X_train_scaled, y_train)
    
    # 3. Evaluate the performance
    print("Step 3: Evaluating performance...")
    y_pred = svm_clf.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nFinal Accuracy: {accuracy:.4f}")
    
    print("\nDetailed Classification Report:")
    # We specify labels=all_labels to include classes even if they are missing from the test set
    print(classification_report(y_test, y_pred, labels=all_labels, target_names=all_names, zero_division=0))
    
    # 4. Visualize the results
    print("\nStep 4: Generating visualizations...")
    
    # A. Confusion Matrix
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_test, y_pred, labels=all_labels)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=all_names, yticklabels=all_names)
    plt.title('Confusion Matrix: Predictions vs Actual')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.savefig('task2_confusion_matrix.png')
    
    # B. Decision Boundaries
    h = .05 
    x_min, x_max = X_train_scaled[:, 0].min() - 0.5, X_train_scaled[:, 0].max() + 0.5
    y_min, y_max = X_train_scaled[:, 2].min() - 0.5, X_train_scaled[:, 2].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    
    mesh_data = np.zeros((xx.ravel().shape[0], 6))
    mesh_data[:, 0] = xx.ravel()
    mesh_data[:, 2] = yy.ravel()
    
    Z = svm_clf.predict(mesh_data)
    Z = Z.reshape(xx.shape)
    
    plt.figure(figsize=(12, 9))
    plt.contourf(xx, yy, Z, cmap='tab10', alpha=0.3)
    
    for label_id in all_labels:
        mask = (y_train == label_id)
        if np.any(mask):
            plt.scatter(X_train_scaled[mask, 0], X_train_scaled[mask, 2], 
                        label=label_map[label_id], edgecolors='k', s=50)
    
    plt.title('SVM Decision Boundaries (Mean Red vs Mean Green)')
    plt.xlabel('Mean Red (Scaled)')
    plt.ylabel('Mean Green (Scaled)')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('task2_decision_boundaries.png')
    
    print("\nAll tasks completed. Visualizations saved.")

if __name__ == "__main__":
    main()
