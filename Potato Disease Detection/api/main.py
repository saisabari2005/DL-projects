from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
import tensorflow as tf
import numpy as np
import io

app = FastAPI()
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

origins = ["http://localhost:3000"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Load your TensorFlow model
MODEL_PATH = r"C:\Users\Acer.DESKTOP-TSARLU6\OneDrive\Documents\DL\tensorflow\Potato Disease Detection\tomato_main.h5"
CLASS_NAMES = [
    'TOMATO BACTERIAL SPOT',
    'TOMATO EARLY BLIGHT',
    'TOMATO LATE BLIGHT',
    'TOMATO LEAF MOLD',
    'TOMATO SEPTORIA LEAF SPOT',
    'TOMATO SPIDER MITES TWO-SPOTTED SPIDER MITE',
    'TOMATO TARGET SPOT',
    'TOMATO YELLOW LEAF CURL VIRUS',
    'TOMATO MOSAIC VIRUS',
    'TOMATO HEALTHY'
]

# Change to your actual model path
model = tf.keras.models.load_model(MODEL_PATH)

# Define image preprocessing function
def transform_image(image_bytes):
    image = np.array(Image.open(io.BytesIO(image_bytes)))
    image_array = np.expand_dims(image, axis=0)
    return image_array
@app.get('/hello')
async def hello():
    return "Hi my Name is Sai"
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        image_array = transform_image(image_bytes)
        
        predictions = model.predict(image_array)
        predicted_class = CLASS_NAMES[np.argmax(predictions, axis=1)[0]]
        confidence=np.max(predictions)
        return JSONResponse(content={"prediction": str(predicted_class),
                                     'CONFIDENCE':float(confidence)})
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="localhost", port=8000)
