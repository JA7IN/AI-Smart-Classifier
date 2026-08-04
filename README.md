# AI-Powered Smart Classifier (Custom ML Pipeline)

A production-grade, end-to-end Python pipeline for an **AI-Powered Smart Classifier** designed to automatically classify e-commerce support tickets. 

Due to strict Windows Application Control policy rules restricting the loading of user-writable C-extension binary DLLs (such as scikit-learn's `_libsvm`), this project implements a **custom, pure Python & NumPy machine learning engine** matching the `scikit-learn` API surface. This approach bypasses standard system policy blocks while delivering highly optimized model training and inference.

---

## 🏗️ Architecture & Project Layout

```text
AI smart classifier/
├── data/
│   ├── raw_tickets.csv         # Synthesized raw support tickets (with missing values/outliers)
│   └── cleaned_tickets.csv     # Cleaned, preprocessed support tickets
├── plots/
│   ├── class_distribution.png
│   ├── text_length_distribution.png
│   ├── model_comparison.png
│   └── confusion_matrix.png
├── models/
│   ├── tfidf_vectorizer.pkl    # Serialized Custom TF-IDF Vectorizer
│   └── best_model.pkl          # Serialized winner classification model (Logistic Regression)
├── src/
│   ├── __init__.py
│   ├── custom_models.py        # Custom ML classes (TF-IDF, Logistic Regression OVR, Random Forest)
│   ├── data_generator.py       # Synthesizes ticket text and injects data-quality flaws
│   ├── preprocess.py           # Preprocessing pipeline (missing values, text cleaning, IQR outliers)
│   ├── eda.py                  # Exploratory Data Analysis & visual plot generator
│   ├── train.py                # Pipeline trainer comparing Logistic Regression vs. Random Forest
│   └── predict.py              # CLI and interactive shell inference client
├── requirements.txt            # System dependencies
└── README.md                   # Project documentation (this file)
```

---

## ⚙️ Setup & Requirements

Make sure you have a system installation of Python 3.x (with NumPy and Pandas pre-installed, or writeable site-packages).

To run the pipeline, ensure the following core python packages are installed on your environment (defined in `requirements.txt`):
* `pandas`
* `numpy`
* `matplotlib`
* `seaborn`
* `joblib`

Install dependencies using:
```bash
pip install -r requirements.txt
```

---

## 🚀 Execution Workflow

To run the end-to-end pipeline, execute the scripts sequentially from the project root:

### 1. Synthesize Data
Generates a realistic support ticket dataset across 5 categories, with injected errors (missing labels, missing texts, and text length outliers/spam):
```bash
python src/data_generator.py
```

### 2. Run Data Preprocessing
Cleans text fields, removes rows with missing values, and applies **IQR (Interquartile Range) filtering** to prune length outliers (shortest/longest messages):
```bash
python src/preprocess.py
```

### 3. Run Exploratory Data Analysis (EDA)
Generates visualizations showing class distribution and word length distribution under `plots/` and outputs key TF-IDF keywords:
```bash
python src/eda.py
```

### 4. Train & Evaluate Models
Extracts text features using the Custom TF-IDF Vectorizer, fits a custom **Multiclass Logistic Regression (One-vs-Rest)** and a custom **Random Forest**, compares their accuracy, generates confusion matrices, and serializes the best model under `models/`:
```bash
python src/train.py
```

### 5. Interactive Inference Client
Predict a category for single ticket strings using the CLI:
```bash
python src/predict.py --text "My billing address is incorrect, please refund my purchase."
```
Or launch the **interactive prompt shell** by running the script without arguments:
```bash
python src/predict.py
```

---

## 📊 Model Performance & Evaluation

The models were evaluated on an 80/20 stratified test split (386 test samples).

### 1. Accuracy Summary

| Model | Test Accuracy | Details |
| :--- | :--- | :--- |
| **Logistic Regression (Custom)** | **100.00%** | Winner. Regularized OvR gradient descent converged perfectly. |
| **Random Forest (Custom)** | **77.20%** | Shallow trees (`max_depth=8`, 10 estimators) restricted due to sparsity. |

*Note: Logistic Regression achieves perfect accuracy because the synthesized ticket texts contain strong, linearly separable signals (e.g., specific terms like `invoice`, `password`, `tracking` mapped to individual categories).*

### 2. Winner Classification Report (Logistic Regression)

```text
Class                     Precision  Recall     F1-Score   Support   
----------------------------------------------------------------------
Account Management        1.0000     1.0000     1.0000     58        
Billing & Payments        1.0000     1.0000     1.0000     97        
General Inquiry           1.0000     1.0000     1.0000     67        
Shipping & Delivery       1.0000     1.0000     1.0000     77        
Technical Support         1.0000     1.0000     1.0000     87        
```

### 3. Visual Reports
All visual evaluation plots are saved inside the `plots/` folder:
* **`plots/model_comparison.png`**: Compares test accuracy between Logistic Regression and Random Forest.
* **`plots/confusion_matrix.png`**: Shows predictions vs. actual labels for the winner Logistic Regression model.
* **`plots/class_distribution.png`**: Breakdown of tickets per category.
* **`plots/text_length_distribution.png`**: Distribution of document lengths after removing outlier spam/short text.
