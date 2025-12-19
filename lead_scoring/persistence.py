# persistence.py
import joblib

def save_model(model, path):
    saved = joblib.dump(model, path)
    return saved

def load_model(path):
    loaded = joblib.load(path)
    return loaded