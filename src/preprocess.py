import os
import re
import pandas as pd
import numpy as np

def clean_text(text):
    """
    Cleans raw text by lowering case, removing special characters/punctuation, 
    and removing excess whitespace.
    """
    if pd.isna(text) or not isinstance(text, str):
        return ""
    
    # 1. Lowercase text
    text = text.lower()
    
    # 2. Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # 3. Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    # 4. Remove special characters and punctuation (keep letters, numbers, spaces)
    text = re.sub(r'[^a-z0-9\s#\-]', ' ', text)
    
    # 5. Replace multiple whitespaces with a single space and strip
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def detect_outliers_iqr(df, column_name):
    """
    Detects outlier rows based on the IQR of the length of text in column_name.
    """
    # Calculate word count for each text
    word_counts = df[column_name].apply(lambda x: len(str(x).split()))
    
    q1 = word_counts.quantile(0.25)
    q3 = word_counts.quantile(0.75)
    iqr = q3 - q1
    
    lower_bound = max(2, q1 - 1.5 * iqr) # at least 2 words
    upper_bound = q3 + 1.5 * iqr
    
    outliers_mask = (word_counts < lower_bound) | (word_counts > upper_bound)
    
    print(f"IQR Outlier detection on word count:")
    print(f"  Q1 (25th percentile): {q1:.1f} words")
    print(f"  Q3 (75th percentile): {q3:.1f} words")
    print(f"  IQR: {iqr:.1f} words")
    print(f"  Lower Bound (min 2): {lower_bound:.1f} words")
    print(f"  Upper Bound: {upper_bound:.1f} words")
    print(f"  Detected {outliers_mask.sum()} outliers out of {len(df)} rows.")
    
    return outliers_mask, word_counts

def main():
    print("Starting preprocessing and cleaning workflow...")
    
    raw_path = os.path.join("data", "raw_tickets.csv")
    cleaned_path = os.path.join("data", "cleaned_tickets.csv")
    
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Raw data file not found at {raw_path}. Run data_generator.py first.")
        
    df = pd.read_csv(raw_path)
    initial_count = len(df)
    print(f"Loaded raw dataset containing {initial_count} rows.")
    
    # 1. Handle Missing Values
    print("\n1. Checking for missing values...")
    missing_text = df["ticket_text"].isna().sum()
    missing_cat = df["category"].isna().sum()
    print(f"  Missing ticket_text: {missing_text}")
    print(f"  Missing category: {missing_cat}")
    
    # Drop rows where text or category is missing
    df = df.dropna(subset=["ticket_text", "category"])
    after_nan_count = len(df)
    print(f"  Dropped {initial_count - after_nan_count} rows with missing values. Remaining: {after_nan_count}")
    
    # 2. Text Cleaning
    print("\n2. Cleaning ticket text...")
    df["cleaned_text"] = df["ticket_text"].apply(clean_text)
    
    # Drop rows where cleaned text is empty
    empty_clean_mask = df["cleaned_text"] == ""
    empty_clean_count = empty_clean_mask.sum()
    if empty_clean_count > 0:
        df = df[~empty_clean_mask]
        print(f"  Dropped {empty_clean_count} rows where text was empty after cleaning.")
        
    # 3. Outlier Review and Removal
    print("\n3. Performing outlier review based on word count...")
    outliers_mask, word_counts = detect_outliers_iqr(df, "cleaned_text")
    
    # Print some examples of outliers
    outliers_df = df[outliers_mask].copy()
    outliers_df["word_count"] = word_counts[outliers_mask]
    
    print("\nSample outliers identified for removal:")
    # Print top 5 shortest/longest outliers
    sample_outliers = outliers_df.sort_values(by="word_count")
    for idx, row in sample_outliers.head(5).iterrows():
        print(f"  [Short] ID: {row['ticket_id']} | Category: {row['category']} | Words: {row['word_count']} | Text: '{row['cleaned_text']}'")
    for idx, row in sample_outliers.tail(5).iterrows():
        if row['ticket_id'] not in sample_outliers.head(5)['ticket_id'].values:
            print(f"  [Long] ID: {row['ticket_id']} | Category: {row['category']} | Words: {row['word_count']} | Text: '{row['cleaned_text'][:80]}...'")
            
    # Filter out outliers
    df_cleaned = df[~outliers_mask].copy()
    final_count = len(df_cleaned)
    print(f"\nRemoved {len(df) - final_count} outlier rows. Final dataset contains {final_count} rows.")
    
    # Save cleaned data
    df_cleaned.to_csv(cleaned_path, index=False)
    print(f"Saved cleaned dataset to: {cleaned_path}")
    
    # Show class distribution after preprocessing
    print("\nCleaned Class Distribution:")
    print(df_cleaned["category"].value_counts())

if __name__ == "__main__":
    main()
