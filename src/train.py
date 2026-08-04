import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Import our custom ML classes to bypass scikit-learn DLL block
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from custom_models import (
    custom_train_test_split,
    custom_accuracy_score,
    custom_confusion_matrix,
    custom_classification_report,
    CustomTfidfVectorizer,
    CustomLogisticRegression,
    CustomRandomForest
)

def main():
    print("Starting Model Training and Evaluation (Custom Engine)...")
    
    cleaned_path = os.path.join("data", "cleaned_tickets.csv")
    models_dir = "models"
    plots_dir = "plots"
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    
    if not os.path.exists(cleaned_path):
        raise FileNotFoundError(f"Cleaned data file not found at {cleaned_path}. Run preprocess.py first.")
        
    df = pd.read_csv(cleaned_path)
    
    X = df["cleaned_text"]
    y = df["category"]
    
    # 1. Train-Test Split (80/20 stratified split)
    print("\n1. Splitting data into train and test sets (80% train, 20% test)...")
    X_train_raw, X_test_raw, y_train, y_test = custom_train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    print(f"  Training set size: {len(X_train_raw)}")
    print(f"  Testing set size: {len(X_test_raw)}")
    
    # 2. TF-IDF Feature Extraction
    print("\n2. Vectorizing text data using Custom TF-IDF...")
    vectorizer = CustomTfidfVectorizer(
        ngram_range=(1, 2),    # extract both unigrams and bigrams
        max_features=1000,     # vocabulary limit to reduce dimensionality for custom training
        sublinear_tf=True,     # sublinear tf scaling
        stop_words='english'   # stop words filtering
    )
    
    X_train = vectorizer.fit_transform(X_train_raw)
    X_test = vectorizer.transform(X_test_raw)
    
    # Save the vectorizer
    vectorizer_path = os.path.join(models_dir, "tfidf_vectorizer.pkl")
    joblib.dump(vectorizer, vectorizer_path)
    print(f"  Saved TF-IDF Vectorizer to: {vectorizer_path}")
    print(f"  TF-IDF feature dimensions: {X_train.shape}")
    
    # 3. Model Training
    
    # --- Custom Logistic Regression ---
    print("\n3. Training Custom Logistic Regression Classifier...")
    # Using optimized parameters for text classification
    lr_model = CustomLogisticRegression(alpha=0.8, C_reg=0.0001, epochs=250)
    lr_model.fit(X_train, y_train)
    
    # Evaluate LR
    y_pred_lr = lr_model.predict(X_test)
    acc_lr = custom_accuracy_score(y_test, y_pred_lr)
    print(f"  Logistic Regression Test Accuracy: {acc_lr:.4%}")
    
    # --- Custom Random Forest ---
    print("\n4. Training Custom Random Forest Classifier...")
    rf_model = CustomRandomForest(n_estimators=10, max_depth=8, min_samples_split=2)
    rf_model.fit(X_train, y_train)
    
    # Evaluate RF
    y_pred_rf = rf_model.predict(X_test)
    acc_rf = custom_accuracy_score(y_test, y_pred_rf)
    print(f"  Random Forest Test Accuracy: {acc_rf:.4%}")
    
    # 4. Compare and Select Best Model
    print("\n5. Comparing Model Performance...")
    
    # Plot Comparison
    plt.figure(figsize=(6, 4))
    sns.barplot(x=["Logistic Regression", "Random Forest"], y=[acc_lr, acc_rf], palette=["#2980b9", "#27ae60"])
    plt.ylabel("Accuracy Score")
    plt.title("Model Accuracy Comparison", pad=15, weight="bold")
    plt.ylim(0, 1.0)
    # Add values on top of bars
    for i, val in enumerate([acc_lr, acc_rf]):
        plt.text(i, val + 0.02, f"{val:.2%}", ha="center", weight="bold")
    plt.tight_layout()
    comparison_plot_path = os.path.join(plots_dir, "model_comparison.png")
    plt.savefig(comparison_plot_path, dpi=300)
    plt.close()
    print(f"  Saved comparison chart to: {comparison_plot_path}")
    
    # Determine the best model
    if acc_lr >= acc_rf:
        best_model = lr_model
        best_name = "Logistic Regression"
        best_acc = acc_lr
        y_pred_best = y_pred_lr
    else:
        best_model = rf_model
        best_name = "Random Forest"
        best_acc = acc_rf
        y_pred_best = y_pred_rf
        
    print(f"  Winner: **{best_name}** with accuracy of **{best_acc:.2%}**")
    
    # Save winner model
    model_path = os.path.join(models_dir, "best_model.pkl")
    joblib.dump(best_model, model_path)
    print(f"  Saved best model to: {model_path}")
    
    # 5. Detailed Evaluation of the Best Model
    print(f"\n6. Compiling Detailed Evaluation Reports for {best_name}...")
    
    # Classification Report
    report = custom_classification_report(y_test, y_pred_best)
    print("\nClassification Report:")
    print(report)
    
    report_path = os.path.join(plots_dir, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Best Model: {best_name}\n")
        f.write(f"Test Accuracy: {best_acc:.4%}\n\n")
        f.write(custom_classification_report(y_test, y_pred_best))
    print(f"  Saved text classification report to: {report_path}")
    
    # Confusion Matrix Plot
    plt.figure(figsize=(10, 8))
    labels = sorted(list(set(y_test)))
    cm = custom_confusion_matrix(y_test, y_pred_best, labels=labels)
    
    sns.heatmap(
        cm, 
        annot=True, 
        fmt="d", 
        cmap="Blues", 
        xticklabels=labels, 
        yticklabels=labels,
        cbar=False,
        annot_kws={"size": 12, "weight": "bold"}
    )
    plt.title(f"Confusion Matrix - {best_name}", pad=20, weight="bold", size=16)
    plt.xlabel("Predicted Label", labelpad=15, size=14)
    plt.ylabel("True Label", labelpad=15, size=14)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    cm_plot_path = os.path.join(plots_dir, "confusion_matrix.png")
    plt.savefig(cm_plot_path, dpi=300)
    plt.close()
    print(f"  Saved Confusion Matrix plot to: {cm_plot_path}")
    
    print("\nTraining and Evaluation pipeline complete!")

if __name__ == "__main__":
    main()
