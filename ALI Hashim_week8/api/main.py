from pathlib import Path
import io
import sys

import joblib
import pytesseract
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from week7_extraction import extract_amounts, extract_dates, extract_entities


class DocumentService:
    def __init__(self, root_dir):
        self.root_dir = Path(root_dir)
        self.vectorizer = joblib.load(self.root_dir / 'models' / 'vectorizer.pkl')
        self.classifier = joblib.load(self.root_dir / 'models' / 'classifier.pkl')

    def image_from_upload(self, contents):
        return Image.open(io.BytesIO(contents)).convert('RGB')

    def text_from_image(self, image):
        return pytesseract.image_to_string(image)

    def classify(self, text):
        vector = self.vectorizer.transform([text])
        label = self.classifier.predict(vector)[0]
        probabilities = self.classifier.predict_proba(vector)[0]
        probability_map = {
            name: float(score)
            for name, score in zip(self.classifier.classes_, probabilities)
        }
        return label, float(max(probabilities)), probability_map

    def extract(self, text):
        return {
            'dates': extract_dates(text),
            'amounts': extract_amounts(text),
            'entities': extract_entities(text),
        }


app = FastAPI(
    title='Document Intelligence API',
    description='OCR, classification, and information extraction',
    version='1.0.0',
)
service = DocumentService(ROOT_DIR)


@app.get('/')
def root():
    return {
        'message': 'Document Intelligence API',
        'version': '1.0.0',
        'endpoints': ['/classify', '/extract', '/process'],
    }


@app.post('/classify')
async def classify_document(file: UploadFile = File(...)):
    try:
        image = service.image_from_upload(await file.read())
        text = service.text_from_image(image)
        label, confidence, probability_map = service.classify(text)
        return {
            'document_type': label,
            'confidence': confidence,
            'all_probabilities': probability_map,
        }
    except Exception as exc:
        return JSONResponse(status_code=500, content={'error': str(exc)})


@app.post('/extract')
async def extract_information(file: UploadFile = File(...)):
    try:
        image = service.image_from_upload(await file.read())
        text = service.text_from_image(image)
        data = service.extract(text)
        data['raw_text'] = text[:500]
        return data
    except Exception as exc:
        return JSONResponse(status_code=500, content={'error': str(exc)})


@app.post('/process')
async def process_document(file: UploadFile = File(...)):
    try:
        image = service.image_from_upload(await file.read())
        text = service.text_from_image(image)
        label, confidence, _ = service.classify(text)
        return {
            'document_type': label,
            'confidence': confidence,
            'extracted_data': service.extract(text),
            'status': 'success',
        }
    except Exception as exc:
        return JSONResponse(status_code=500, content={'error': str(exc), 'status': 'failed'})
