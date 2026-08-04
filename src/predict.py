import os
import argparse
import joblib
import pandas as pd
import numpy as np

# Import the clean_text function from preprocess.py
# Since it is in the same directory, we can append to sys.path or import directly.
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_text

def load_inference_pipeline():
    """
    Loads the saved model and vectorizer from the models directory.
    """
    models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    model_path = os.path.join(models_dir, "best_model.pkl")
    vectorizer_path = os.path.join(models_dir, "tfidf_vectorizer.pkl")
    
    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        raise FileNotFoundError(
            "Model files not found! Please run src/train.py first to train and save the model."
        )
        
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer

def predict(text, model, vectorizer):
    """
    Cleans text, transforms it, and returns the predicted label and class probabilities.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return "Unknown / Empty text", 0.0, {}
        
    # Transform text using the vectorized vocabulary
    features = vectorizer.transform([cleaned])
    
    # Predict label
    prediction = model.predict(features)[0]
    
    # Get probabilities
    probabilities = model.predict_proba(features)[0]
    classes = model.classes_
    
    # Map classes to probabilities
    prob_dict = {cls: float(prob) for cls, prob in zip(classes, probabilities)}
    confidence = prob_dict[prediction]
    
    return prediction, confidence, prob_dict

def main():
    parser = argparse.ArgumentParser(description="AI-Powered Smart Classifier - Inference Engine")
    parser.add_argument(
        "--text", 
        type=str, 
        help="The support ticket text to classify. If omitted, will launch interactive shell."
    )
    args = parser.parse_args()
    
    try:
        model, vectorizer = load_inference_pipeline()
    except Exception as e:
        print(f"Error loading pipeline: {e}")
        print("Please ensure you have generated raw data, preprocessed it, and run the training script.")
        return

    # Check if a single text was provided in CLI
    if args.text:
        pred, conf, probs = predict(args.text, model, vectorizer)
        print(f"\nInput: '{args.text}'")
        print(f"Predicted Class: {pred} (Confidence: {conf:.2%})")
        print("\nAll probabilities:")
        for cls, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True):
            print(f"  - {cls:<25}: {prob:.2%}")
    else:
        # Enter interactive shell
        print("="*60)
        print("    AI-Powered Smart Classifier - Interactive Shell")
        print("    Type 'exit' or 'quit' to close.")
        print("="*60)
        
        while True:
            try:
                user_input = input("\nEnter support ticket text: ").strip()
                if not user_input:
                    continue
                if user_input.lower() in ['exit', 'quit']:
                    print("Exiting. Goodbye!")
                    break
                    
                pred, conf, probs = predict(user_input, model, vectorizer)
                print("-" * 50)
                print(f"Prediction: \033[1;32m{pred}\033[0m")
                print(f"Confidence: \033[1;36m{conf:.2%}\033[0m")
                print("\nProbability Distribution:")
                for cls, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True):
                    print(f"  {cls:<22}: {prob:.1%}")
                print("-" * 50)
                
            except KeyboardInterrupt:
                print("\nExiting. Goodbye!")
                break
            except Exception as e:
                print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
