import pandas as pd
import random

# Categories and their typical phrases
categories_data = {
    "Billing": [
        "I was charged twice for my subscription.",
        "How can I update my credit card information?",
        "I want a refund for the last transaction.",
        "My payment failed, please help.",
        "Where can I find my invoice?",
        "I have a question about my monthly bill.",
        "Cancel my subscription and stop charging me.",
        "The price on my receipt is incorrect.",
        "I am being billed for a service I don't use.",
        "Payment issue with my bank account."
    ],
    "Technical": [
        "The app keeps crashing on my phone.",
        "I cannot login to my account.",
        "The website is very slow today.",
        "I'm getting a 404 error on the dashboard.",
        "The software won't install on my Windows machine.",
        "My data is not syncing across devices.",
        "How do I reset my password?",
        "The integration with Slack is not working.",
        "I found a bug in the settings menu.",
        "The API returns an internal server error."
    ],
    "General Query": [
        "What are your business hours?",
        "Do you have a physical office?",
        "How can I contact the sales team?",
        "Is there a discount for non-profits?",
        "Can I use your service for free?",
        "What features are included in the Pro plan?",
        "I have a general question about the platform.",
        "Is there a mobile app available?",
        "How do I delete my account?",
        "Can you send me a demo video?"
    ]
}

priorities = ["Low", "Medium", "High"]

def generate_synthetic_data(num_samples=600):
    data = []
    for _ in range(num_samples):
        category = random.choice(list(categories_data.keys()))
        text = random.choice(categories_data[category])
        
        # Add some randomness to text to make it more realistic
        variations = [
            "", " Please help.", " Urgent!", " ASAP.", " thanks.", " I am frustrated.",
            " Need assistance.", " Any updates?", " I've tried everything."
        ]
        text += random.choice(variations)
        
        # Simple logic for priority (just to have some pattern)
        if "urgent" in text.lower() or "failed" in text.lower() or "crash" in text.lower() or "charged twice" in text.lower():
            priority = "High"
        elif "bug" in text.lower() or "sync" in text.lower() or "refund" in text.lower() or "login" in text.lower():
            priority = "Medium"
        else:
            priority = "Low"
            
        # Add a bit of noise to priority
        if random.random() < 0.1:
            priority = random.choice(priorities)
            
        data.append({"ticket_text": text, "category": category, "priority": priority})
    
    return pd.DataFrame(data)

if __name__ == "__main__":
    df = generate_synthetic_data(1000)
    df.to_csv("tickets_dataset.csv", index=False)
    print(f"Generated 1000 samples and saved to tickets_dataset.csv")
    print(df.head())
