import uvicorn
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from transformers import pipeline
from PIL import Image
import io
import json
from pathlib import Path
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

app.mount("/3d-files", StaticFiles(directory="data/3d"), name="3d-files")

# Configure templates
templates = Jinja2Templates(directory="templates")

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

@app.get("/3d/{pokemon_name}", response_class=HTMLResponse)
async def get_pokemon_3d(pokemon_name: str):
    try:
        # Load pokemon data
        pokemon_data_path = Path("data/pokemon-data.json")
        with open(pokemon_data_path, 'r') as f:
            pokemon_list = json.load(f)
        
        # Find pokemon by name (case-insensitive match on forms[0].name)
        pokemon_name_lower = pokemon_name.lower()
        matched_pokemon = None
        
        for pokemon in pokemon_list:
            if pokemon.get('forms') and len(pokemon['forms']) > 0:
                if pokemon['forms'][0]['name'].lower() == pokemon_name_lower:
                    matched_pokemon = pokemon
                    break
        
        if not matched_pokemon:
            raise HTTPException(status_code=404, detail=f"Pokemon '{pokemon_name}' not found")
        
        model_url = matched_pokemon['forms'][0]['model']
        pokemon_display_name = matched_pokemon['forms'][0]['name']
        
        # Render template
        return templates.TemplateResponse(
            "pokemon_3d.html",
            {
                "request": {},  # Required by Jinja2Templates but not used in this template
                "pokemon_name": pokemon_display_name,
                "model_url": model_url
            }
        )
        
    except FileNotFoundError:
        raise HTTPException(status_code=500, detail="Pokemon data file not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

