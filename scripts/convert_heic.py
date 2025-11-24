import os
from PIL import Image
from pillow_heif import register_heif_opener


def convert_heic_to_jpg():
    # Register HEIC opener with Pillow
    register_heif_opener()

    samples_dir = "data/samples"

    # Iterate through files in the directory
    for filename in os.listdir(samples_dir):
        if filename.lower().endswith(".heic"):
            heic_path = os.path.join(samples_dir, filename)
            jpg_filename = os.path.splitext(filename)[0] + ".jpg"
            jpg_path = os.path.join(samples_dir, jpg_filename)

            try:
                print(f"Converting {filename} to {jpg_filename}...")
                # Open the HEIC file
                image = Image.open(heic_path)
                # Convert to RGB (HEIC might be RGBA or other modes)
                image = image.convert("RGB")
                # Save as JPG
                image.save(jpg_path, "JPEG", quality=90)
                print(f"Saved {jpg_path}")
            except Exception as e:
                print(f"Failed to convert {filename}: {e}")


if __name__ == "__main__":
    convert_heic_to_jpg()
