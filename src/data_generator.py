import os
import random
import numpy as np
import pandas as pd

# Define categories
CATEGORIES = [
    "Technical Support",
    "Billing & Payments",
    "Shipping & Delivery",
    "Account Management",
    "General Inquiry"
]

# Text templates for each category to synthesize realistic ticket text
TEMPLATES = {
    "Technical Support": [
        "The app keeps crashing every time I try to click the checkout button. Please help!",
        "I am unable to log in to my account. It just says loading forever.",
        "Getting a 500 internal server error when trying to upload my profile picture.",
        "The website is extremely slow today. It keeps timing out when loading the catalog.",
        "My password reset link is broken. I click it and get a page not found error.",
        "The mobile app freezes on the splash screen on my Android phone.",
        "I cannot sync my calendar with the app, the integration is failing.",
        "The search bar doesn't return any results even for common items.",
        "I got logged out automatically and now it won't accept my credentials.",
        "Getting error code ERR_CONNECTION_TIMED_OUT when trying to access my dashboard."
    ],
    "Billing & Payments": [
        "I noticed a duplicate charge on my credit card invoice. Please refund the extra charge.",
        "My payment was declined, but my bank account shows the money was deducted.",
        "How can I download the VAT invoice for my last purchase on July 15?",
        "I want to cancel my premium subscription and request a partial refund.",
        "Can you update my billing address and change my credit card details?",
        "I was charged for a subscription renewal even though I cancelled it last week.",
        "My coupon code was not applied at checkout, and I was charged full price.",
        "What payment methods do you accept? Do you support PayPal or Apple Pay?",
        "My account says payment failed, but my card is active and valid.",
        "Why is there a recurring fee of $19.99 on my account? I did not sign up for this."
    ],
    "Shipping & Delivery": [
        "My order #109283 is marked as delivered, but I have not received it yet.",
        "Where is my package? The tracking link has not updated in the last 4 days.",
        "The package arrived today but the item inside is completely shattered and damaged.",
        "I need to change my shipping address from 456 Elm St to 789 Pine Rd before it ships.",
        "Do you offer international shipping to Germany? If so, what are the shipping rates?",
        "My shipment is delayed. It was supposed to arrive yesterday.",
        "I received the wrong item in my package. I ordered a blue shirt but got a red one.",
        "Why did my order get split into two different shipments? I only received one tracking number.",
        "Is it possible to expedite my shipping for order #293847? I need it by Friday.",
        "The delivery courier left my package in the rain and the contents are ruined."
    ],
    "Account Management": [
        "I want to permanently delete my account and remove all my personal details.",
        "How do I enable two-factor authentication (2FA) on my profile for extra security?",
        "I need to change my email address from old_email@test.com to new_email@test.com.",
        "My account has been locked or suspended. Can you tell me why and how to unlock it?",
        "How do I change my notification preferences? I am getting too many emails.",
        "I cannot update my profile username. It keeps saying 'username already exists'.",
        "How can I link my Google account to my existing profile?",
        "I forgot my security questions and cannot access my account settings.",
        "Where can I see my login history and active sessions?",
        "Please help me reactivate my account that I deactivated last month."
    ],
    "General Inquiry": [
        "What are your customer support office hours during the upcoming public holidays?",
        "Do you have a physical brick-and-mortar retail store in Chicago that I can visit?",
        "Is there a wholesale discount if I want to buy 100 units of your product?",
        "How can I contact your customer support team via phone? I cannot find a phone number.",
        "Do you sell electronic gift cards on your website? How long are they valid?",
        "Where can I find the user manual and specification sheet for the smart humidifier?",
        "Are your packaging materials biodegradable or recyclable?",
        "Do you offer student or military discounts on your products?",
        "When will the wireless headphones be back in stock?",
        "Can I customize the product with an engraved name or logo?"
    ]
}

# Vocabulary filler words to make sentences more diverse and natural
FILLER_PHRASES = [
    "I have been a customer for a while and",
    "Could someone please look into this as soon as possible?",
    "This is very frustrating because",
    "I tried troubleshooting this myself but nothing worked.",
    "Please let me know the next steps.",
    "Let me know if you need more information from my end.",
    "I am writing because",
    "Thank you for your assistance with this matter.",
    "Hope to hear back from you soon.",
    "Any help would be greatly appreciated."
]

def generate_text(category):
    # Select a base template
    base = random.choice(TEMPLATES[category])
    
    # Randomly append or prepend filler phrases
    if random.random() < 0.6:
        filler = random.choice(FILLER_PHRASES)
        if random.random() < 0.5:
            text = f"{filler} {base.lower()}"
        else:
            text = f"{base} {filler}"
    else:
        text = base
        
    # Introduce random typos occasionally (in 10% of cases)
    if random.random() < 0.1:
        words = text.split()
        if len(words) > 3:
            idx = random.randint(0, len(words) - 1)
            words[idx] = words[idx].replace("th", "ht").replace("ie", "ei").replace("o", "0")
            text = " ".join(words)
            
    return text

def main():
    print("Starting raw support ticket dataset generation...")
    
    # Ensure data directory exists
    os.makedirs("data", exist_ok=True)
    
    random.seed(42)
    np.random.seed(42)
    
    records = []
    
    # Generate ~2000 samples with slight class imbalance
    # We will generate more Billing & Payments/Technical Support than Account Management
    class_sizes = {
        "Technical Support": 450,
        "Billing & Payments": 500,
        "Shipping & Delivery": 400,
        "Account Management": 300,
        "General Inquiry": 350
    }
    
    for category, count in class_sizes.items():
        for _ in range(count):
            text = generate_text(category)
            records.append({
                "ticket_text": text,
                "category": category
            })
            
    # Introduce data quality issues
    print("Introducing artificial flaws into the dataset...")
    
    df = pd.DataFrame(records)
    
    # 1. Add missing text fields (approx 1.5%)
    missing_text_indices = df.sample(frac=0.015, random_state=42).index
    df.loc[missing_text_indices, "ticket_text"] = np.nan
    
    # 2. Add missing labels (approx 1.5%)
    missing_label_indices = df.sample(frac=0.015, random_state=99).index
    df.loc[missing_label_indices, "category"] = np.nan
    
    # 3. Add text length outliers (e.g. extremely short text or extremely long texts/spam)
    # Very short text
    short_indices = df.sample(n=15, random_state=123).index
    df.loc[short_indices, "ticket_text"] = "help"
    
    # Extremely long spam texts (outliers)
    long_spam_texts = [
        "SPAM! " * 150 + "buy products now at cheap prices!",
        "FREE MONEY " * 200 + "click here to claim your reward",
        "ALERT! " * 120 + "update your bank security details immediately at phishinglink.xyz"
    ]
    long_indices = df.sample(n=3, random_state=456).index
    for idx, text in zip(long_indices, long_spam_texts):
        df.loc[idx, "ticket_text"] = text
        df.loc[idx, "category"] = "General Inquiry"  # put spam under general inquiry
        
    # Shuffle dataset
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    # Add an ID column
    df.insert(0, "ticket_id", [f"TKT-{i:05d}" for i in range(len(df))])
    
    # Save raw CSV
    output_path = os.path.join("data", "raw_tickets.csv")
    df.to_csv(output_path, index=False)
    
    print(f"Data generation complete. Generated {len(df)} records.")
    print(f"Saved raw dataset to: {output_path}")
    print("\nInitial class distribution (including missing labels):")
    print(df["category"].value_counts(dropna=False))

if __name__ == "__main__":
    main()
