from pathlib import Path

import joblib
import pytesseract
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


class DocumentClassifierTrainer:
    def __init__(self, data_dir='training_data', model_dir='models'):
        self.data_dir = Path(data_dir)
        self.model_dir = Path(model_dir)
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english', ngram_range=(1, 2))
        self.classifier = LogisticRegression(max_iter=1000)

    def read_image(self, path):
        try:
            return pytesseract.image_to_string(Image.open(path))
        except Exception:
            return ''

    def load(self):
        documents, labels = [], []
        for folder in sorted(p for p in self.data_dir.iterdir() if p.is_dir()):
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}:
                    text = self.read_image(path)
                    if text.strip():
                        documents.append(text)
                        labels.append(folder.name)
        return documents, labels

    def fit(self, documents, labels):
        X_train, X_test, y_train, y_test = train_test_split(
            documents,
            labels,
            test_size=0.2,
            random_state=42,
            stratify=labels,
        )
        train_vectors = self.vectorizer.fit_transform(X_train)
        test_vectors = self.vectorizer.transform(X_test)
        self.classifier.fit(train_vectors, y_train)
        predicted = self.classifier.predict(test_vectors)
        print(f'Accuracy: {accuracy_score(y_test, predicted):.2%}')
        print(classification_report(y_test, predicted))

    def save(self):
        self.model_dir.mkdir(exist_ok=True)
        joblib.dump(self.vectorizer, self.model_dir / 'vectorizer.pkl')
        joblib.dump(self.classifier, self.model_dir / 'classifier.pkl')

    def run(self):
        documents, labels = self.load()
        if len(documents) < 6:
            raise ValueError('Add training images or confirm Tesseract OCR is installed.')
        self.fit(documents, labels)
        self.save()
        print('Models saved successfully.')


if __name__ == '__main__':
    DocumentClassifierTrainer().run()
