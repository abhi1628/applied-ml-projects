"""Classify leaf photos with the trained model.

    python predict.py path/to/leaf.jpg [more.jpg ...]
"""

import sys
from pathlib import Path

import numpy as np

from plant_data import CLASS_NAMES, HERE, load_image

MODEL_PATH = HERE / "models" / "plant_cnn.keras"


def predict(paths, model=None):
    import keras

    model = model or keras.models.load_model(MODEL_PATH)
    batch = np.stack([load_image(p) for p in paths])
    probs = model.predict(batch, verbose=0)
    return [(CLASS_NAMES[i], float(p[i])) for p, i in zip(probs, probs.argmax(1))]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for path, (label, prob) in zip(sys.argv[1:], predict(sys.argv[1:])):
        print(f"{Path(path).name}: {label} ({prob:.1%})")
