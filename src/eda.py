import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from custom_models import CustomTfidfVectorizer

def main():
    print("Starting Exploratory Data Analysis (EDA)...")
    
    cleaned_path = os.path.join("data", "cleaned_tickets.csv")
    plots_dir = "plots"
    os.makedirs(plots_dir, exist_ok=True)
    
    if not os.path.exists(cleaned_path):
        raise FileNotFoundError(f"Cleaned data file not found at {cleaned_path}. Run preprocess.py first.")
        
    df = pd.read_csv(cleaned_path)
    print(f"Loaded {len(df)} cleaned tickets for analysis.")
    
    # Calculate word count for analysis
    df["word_count"] = df["cleaned_text"].apply(lambda x: len(str(x).split()))
    
    # Set style for premium aesthetics
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 16,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'figure.titlesize': 18
    })
    
    # 1. Class Distribution Plot
    print("\n1. Visualizing class distribution...")
    plt.figure(figsize=(10, 6))
    class_counts = df["category"].value_counts().reset_index()
    class_counts.columns = ["Category", "Count"]
    
    # Sleek palette matching modern aesthetics
    colors = ["#34495e", "#2980b9", "#27ae60", "#8e44ad", "#f39c12"]
    sns.barplot(
        x="Count", 
        y="Category", 
        data=class_counts, 
        palette=colors,
        hue="Category",
        legend=False
    )
    plt.title("Support Ticket Class Distribution", pad=20, weight="bold")
    plt.xlabel("Number of Tickets")
    plt.ylabel("Category")
    plt.tight_layout()
    
    class_dist_plot = os.path.join(plots_dir, "class_distribution.png")
    plt.savefig(class_dist_plot, dpi=300)
    plt.close()
    print(f"  Saved class distribution plot to: {class_dist_plot}")
    
    # 2. Word Count Distribution Plot
    print("\n2. Visualizing word count distribution...")
    plt.figure(figsize=(10, 6))
    sns.histplot(
        df["word_count"], 
        kde=True, 
        color="#2c3e50", 
        bins=15, 
        edgecolor="white",
        line_kws={"linewidth": 3}
    )
    plt.title("Distribution of Ticket Word Lengths", pad=20, weight="bold")
    plt.xlabel("Word Count")
    plt.ylabel("Frequency")
    plt.tight_layout()
    
    length_dist_plot = os.path.join(plots_dir, "text_length_distribution.png")
    plt.savefig(length_dist_plot, dpi=300)
    plt.close()
    print(f"  Saved word length distribution plot to: {length_dist_plot}")
    
    # 3. Term Frequency Analysis (TF-IDF)
    print("\n3. Analyzing top terms per class using TF-IDF...")
    
    for category in df["category"].unique():
        class_docs = df[df["category"] == category]["cleaned_text"]
        
        # Initialize TF-IDF Vectorizer
        vectorizer = CustomTfidfVectorizer(max_features=10)
        tfidf_matrix = vectorizer.fit_transform(class_docs)
        
        # Get feature names and average scores
        feature_names = vectorizer.get_feature_names_out()
        mean_tfidf = np.asarray(tfidf_matrix.mean(axis=0)).flatten()
        
        # Combine and sort
        terms_scores = sorted(zip(feature_names, mean_tfidf), key=lambda x: x[1], reverse=True)
        
        print(f"\nTop distinguishing terms for category '{category}':")
        for term, score in terms_scores[:7]:
            print(f"  - {term:<20} (Mean TF-IDF: {score:.4f})")

    print("\nEDA Completed successfully.")

if __name__ == "__main__":
    main()
