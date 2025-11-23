from transformers import pipeline

def main():
    print("Initializing sentiment analysis pipeline...")
    classifier = pipeline("sentiment-analysis")
    
    text = "I love using Hugging Face transformers!"
    print(f"Analyzing text: '{text}'")
    
    result = classifier(text)
    print(f"Result: {result}")

if __name__ == "__main__":
    main()
