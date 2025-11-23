import os
from transformers import pipeline
from PIL import Image
from pillow_heif import register_heif_opener

# Register HEIC opener
register_heif_opener()
# Use a pipeline as a high-level helper
from transformers import pipeline


def main():
    print("Initializing image classification pipeline...")
    # Use the model specified by the user
    pipe = pipeline("image-classification", model="skshmjn/Pokemon-classifier-gen9-1025")

    
    samples_dir = "data/samples"
    if not os.path.exists(samples_dir):
        print(f"Directory {samples_dir} not found.")
        return

    print(f"Scanning images in {samples_dir}...")
    for filename in os.listdir(samples_dir):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.heic')):
            filepath = os.path.join(samples_dir, filename)
            try:
                print(f"\nProcessing {filename}...")
                # Open image and convert to RGB (transformers expects RGB)
                image = Image.open(filepath).convert("RGB")
                
                # Run classification
                results = pipe(image)
                
                # Print top result
                top_result = results[0]
                print(f"Top prediction: {top_result['label']} (Score: {top_result['score']:.4f})")
                
            except Exception as e:
                print(f"Error processing {filename}: {e}")

if __name__ == "__main__":
    main()
