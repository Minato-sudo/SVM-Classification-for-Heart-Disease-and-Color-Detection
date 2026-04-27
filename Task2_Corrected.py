import os
import cv2
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler

def extract_simple_features(base_dir, list_file):
    with open(os.path.join(base_dir, list_file), 'r') as f:
        lines = f.read().replace('\r', '\n').split('\n')
    
    X, y = [], []
    for line in lines:
        parts = line.strip().rsplit(' ', 1)
        if len(parts) != 2: continue
        path, label = parts[0], int(parts[1])
        img = cv2.imread(os.path.join(base_dir, path))
        if img is None: continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # 6 features: Mean and Std for R, G, B of the WHOLE image
        X.append([np.mean(img[:,:,0]), np.std(img[:,:,0]), np.mean(img[:,:,1]), np.std(img[:,:,1]), np.mean(img[:,:,2]), np.std(img[:,:,2])])
        y.append(label)
    return np.array(X), np.array(y)

def main():
    base_dir = "/home/minato/Documents/i232548_Lab12/ColorClassification"
    print("Extracting simple features (Whole Image)...")
    X_train, y_train = extract_simple_features(base_dir, "images.txt")
    X_test, y_test = extract_simple_features(base_dir, "timages.txt")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Training on {len(X_train)} images, testing on {len(X_test)} images...")
    svm_clf = SVC(kernel='rbf', C=10.0)
    svm_clf.fit(X_train_scaled, y_train)
    
    y_pred = svm_clf.predict(X_test_scaled)
    print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
    
    label_map = {0:'Black', 1:'Blue', 2:'Brown', 3:'Green', 4:'Orange', 5:'Red', 6:'Violet', 7:'White', 8:'Yellow'}
    print(classification_report(y_test, y_pred))

if __name__ == "__main__":
    main()
