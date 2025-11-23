import uvicorn
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from transformers import pipeline
from PIL import Image
import io
from pillow_heif import register_heif_opener
from pydantic import BaseModel
from typing import List

# Register HEIC opener to support HEIC images
register_heif_opener()

class Prediction(BaseModel):
    label: str
    score: float

class ClassificationResponse(BaseModel):
    filename: str
    pokemon: str
    score: float
    all_predictions: List[Prediction]

app = FastAPI(
    title="Pokemon Classifier API",
    description="An API to classify Pokemon images using a fine-tuned model.",
    version="1.0.0"
)

app.mount("/3d", StaticFiles(directory="data/3d"), name="3d")

# Initialize the pipeline globally to avoid reloading it on every request
# In a real production app, you might want to load this lazily or use a lifespan event
print("Loading model...")
classifier = pipeline("image-classification", model="skshmjn/Pokemon-classifier-gen9-1025")
print("Model loaded.")

@app.get("/")
def read_root():
    return FileResponse("static/index.html")

@app.post("/classify", response_model=ClassificationResponse)
async def classify_image(file: UploadFile = File(...)):
    try:
        # Read the file content
        contents = await file.read()
        
        # Open the image using Pillow
        try:
            image = Image.open(io.BytesIO(contents)).convert("RGB")
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid image file")

        # Run classification
        results = classifier(image)
        
        # Get the top result
        top_result = results[0]
        
        return {
            "filename": file.filename,
            "pokemon": top_result["label"],
            "score": top_result["score"],
            "all_predictions": results # Optional: return all predictions
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

