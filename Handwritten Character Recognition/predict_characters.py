import sys
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image, ImageOps, ImageFilter
import matplotlib.pyplot as plt

# 1. Load trained EMNIST character model
model = load_model("emnist_character_model.keras")

# EMNIST Balanced label mapping (47 classes)
label_map = {
    index: label
    for index, label in enumerate(
        "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"
    )
}

def preprocess_image(image_path):
    """Load and preprocess an input image to 28x28 centered format."""
    image = Image.open(image_path).convert("L")
    
    # Invert if the image has a white background (assuming background is brighter than character)
    sample_corner = np.array(image)[0:5, 0:5]
    if np.mean(sample_corner) > 127:
        image = ImageOps.invert(image)

    # Thicken strokes slightly for clearer recognition if needed
    image = image.filter(ImageFilter.MaxFilter(3))

    # Crop tight bounding box around the character
    bbox = image.getbbox()
    if bbox:
        image = image.crop(bbox)

    # Scale to fit inside 20x20 while preserving aspect ratio
    w, h = image.size
    scale = 20.0 / max(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = image.resize((new_w, new_h), Image.Resampling.BICUBIC)

    # Center on 28x28 black canvas
    canvas = Image.new("L", (28, 28), 0)
    pos_x = (28 - new_w) // 2
    pos_y = (28 - new_h) // 2
    canvas.paste(resized, (pos_x, pos_y))

    # Normalize to [0.0, 1.0] and reshape to (1, 28, 28, 1)
    image_array = np.array(canvas, dtype="float32") / 255.0
    return canvas, image_array.reshape(1, 28, 28, 1)

image_path = sys.argv[1] if len(sys.argv) > 1 else "image/digit.png"
print(f"Loading image from: {image_path}")

processed_canvas, model_input = preprocess_image(image_path)

# Predict
predictions = model.predict(model_input, verbose=0)[0]
top_indices = np.argsort(predictions)[::-1][:3]

top_class = top_indices[0]
top_char = label_map.get(top_class, "Unknown")
top_prob = predictions[top_class] * 100

print(f"\n--- Prediction Results ---")
print(f"Predicted Character: '{top_char}' (Confidence: {top_prob:.2f}%)")
print("Top 3 Candidates:")
for i, idx in enumerate(top_indices, start=1):
    char = label_map.get(idx, "?")
    prob = predictions[idx] * 100
    print(f"  {i}. '{char}' (class {idx}): {prob:.2f}%")

# Display processed 28x28 image
plt.imshow(processed_canvas, cmap="gray")
plt.title(f"Predicted: '{top_char}' ({top_prob:.1f}%)")
plt.axis("off")
plt.show()