import requests
import os

def test_classify():
    url = "http://127.0.0.1:8080/classify"
    
    # Find a sample image
    samples_dir = "data/samples"
    image_path = None
    if os.path.exists(samples_dir):
        for f in os.listdir(samples_dir):
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.heic')):
                image_path = os.path.join(samples_dir, f)
                break
    
    if not image_path:
        print("No sample image found to test.")
        return

    print(f"Testing with image: {image_path}")
    
    with open(image_path, "rb") as f:
        files = {"file": (os.path.basename(image_path), f, "image/jpeg")} # MIME type might need adjustment for HEIC but requests usually handles it or server ignores
        try:
            response = requests.post(url, files=files)
            print(f"Status Code: {response.status_code}")
            print(f"Response: {response.json()}")
        except requests.exceptions.ConnectionError:
            print("Failed to connect to the API. Is it running?")

if __name__ == "__main__":
    test_classify()
