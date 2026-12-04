"""Shared transforms; no supervised sentiment classifier is used."""
import re
import unicodedata
import numpy as np

MODEL = 'intfloat/multilingual-e5-base'
SCRIPTS = ('Ethiopic', 'Latin', 'Mixed', 'Other')
CLASSES = ('Negative', 'Neutral', 'Positive')

def clean(text):
    text = unicodedata.normalize('NFKC', str(text))
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def script(text):
    e = bool(re.search(r'[\u1200-\u137f\u1380-\u139f\u2d80-\u2ddf\uab00-\uab2f]', text))
    l = bool(re.search(r'[A-Za-z]', text))
    return 'Mixed' if e and l else 'Ethiopic' if e else 'Latin' if l else 'Other'

def unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

def transform(embedding, text, model):
    v = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
    v = v - model['script_offsets'][SCRIPTS.index(script(text))]
    return unit((v - model['pca_mean']) @ model['pca_components'].T)

def assign(x, model):
    d = np.linalg.norm(model['medoids'] - np.asarray(x).reshape(1, -1), axis=1)
    k = int(np.argmin(d))
    xy = (np.asarray(x).reshape(1,-1) - model['plot_mean']) @ model['plot_components'].T
    return k, d, xy[0]
