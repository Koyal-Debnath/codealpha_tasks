import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image, ImageOps, ImageFilter
import matplotlib.pyplot as plt

# Load model
model = load_model("handwritten_character_model.keras")

# Load your image
image = Image.open("image/digit.png").convert("L")

# Invert colors
image = ImageOps.invert(image)

# Make strokes thicker
image = image.filter(ImageFilter.MaxFilter(5))

# Crop around the digit
bbox = image.getbbox()

if bbox:
    image = image.crop(bbox)

# Resize digit
image.thumbnail((20, 20))

# Create 28x28 canvas
canvas = Image.new("L", (28, 28), 0)

# Center digit
x = (28 - image.width) // 2
y = (28 - image.height) // 2
canvas.paste(image, (x, y))

# Convert to numpy
image_array = np.array(canvas)

# Normalize
image_array = image_array.astype("float32") / 255.0

# Reshape
model_input = image_array.reshape(1, 28, 28, 1)

# Predict
prediction = model.predict(model_input, verbose=0)
predicted_digit = np.argmax(prediction)

# Show processed image
plt.imshow(image_array, cmap="gray")
plt.title(f"Predicted Digit: {predicted_digit}")
plt.axis("off")
plt.show()

print("Predicted Digit:", predicted_digit)