import sys
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image, ImageDraw, ImageOps, ImageFilter
import matplotlib.pyplot as plt

from crnn_model import decode_predictions, VOCAB, ctc_loss

IMG_HEIGHT = 32
IMG_WIDTH = 128

def load_word_model(model_path="crnn_word_model.keras"):
    """Loads trained CRNN word recognition model."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file '{model_path}' not found. Please train it first using train_crnn.py.")
    return load_model(model_path, custom_objects={"ctc_loss": ctc_loss})

def preprocess_word_image(image_path_or_image):
    """
    Preprocesses an input word image into (1, 32, 128, 1) normalized tensor.
    """
    if isinstance(image_path_or_image, str):
        image = Image.open(image_path_or_image).convert("L")
    else:
        image = image_path_or_image.convert("L")

    # Invert colors if image has a bright/white background
    sample_corner = np.array(image)[0:5, 0:5]
    if np.mean(sample_corner) > 127:
        image = ImageOps.invert(image)

    # Crop tight bounding box
    bbox = image.getbbox()
    if bbox:
        image = image.crop(bbox)
    else:
        image = Image.new("L", (10, 10), 0)

    # Scale to fit inside (height=28, max_width=120) preserving aspect ratio
    w, h = image.size
    scale = min(28.0 / max(1, h), 120.0 / max(1, w))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = image.resize((nw, nh), Image.Resampling.BICUBIC)

    # Paste onto standard 32x128 black canvas
    canvas = Image.new("L", (IMG_WIDTH, IMG_HEIGHT), 0)
    pos_x = (IMG_WIDTH - nw) // 2
    pos_y = (IMG_HEIGHT - nh) // 2
    canvas.paste(resized, (pos_x, pos_y))

    # Normalize to [0, 1]
    arr = np.array(canvas, dtype=np.float32) / 255.0
    return canvas, arr.reshape(1, IMG_HEIGHT, IMG_WIDTH, 1)

def predict_word(image_path):
    print(f"Loading CRNN word model...")
    model = load_word_model()

    print(f"Preprocessing word image from: {image_path}")
    canvas, model_input = preprocess_word_image(image_path)

    # Predict
    raw_predictions = model.predict(model_input, verbose=0)
    decoded_texts = decode_predictions(raw_predictions)
    predicted_text = decoded_texts[0]

    print("\n=================================")
    print(f"Predicted Word / Text: '{predicted_text}'")
    print("=================================\n")

    # Display processed word image
    plt.imshow(canvas, cmap="gray")
    plt.title(f"CRNN Prediction: '{predicted_text}'")
    plt.axis("off")
    plt.show()

if __name__ == "__main__":
    img_path = sys.argv[1] if len(sys.argv) > 1 else "image/word_sample.png"
    if not os.path.exists(img_path):
        # Create a sample word image for testing if not present
        os.makedirs("image", exist_ok=True)
        sample = Image.new("L", (200, 60), 0)
        draw = ImageDraw.Draw(sample)
        draw.text((20, 15), "HELLO", fill=255)
        sample.save(img_path)
        print(f"Created sample word image at '{img_path}'.")

    predict_word(img_path)
