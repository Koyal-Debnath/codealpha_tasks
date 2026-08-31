import os
import random
import glob
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps

from crnn_model import build_crnn_model, ctc_loss, decode_predictions, VOCAB, CHAR_TO_NUM

# 1. Configuration
IMG_HEIGHT = 32
IMG_WIDTH = 128
MAX_LABEL_LEN = 8
BATCH_SIZE = 64
EPOCHS = int(os.environ.get("CRNN_EPOCHS", "10"))
STEPS_PER_EPOCH = int(os.environ.get("CRNN_STEPS", "300"))
VAL_STEPS = int(os.environ.get("CRNN_VAL_STEPS", "50"))

# 2. Find available fonts
FONT_PATHS = []
for font_file in glob.glob("C:/Windows/Fonts/*.ttf") + glob.glob("C:/Windows/Fonts/*.TTF"):
    name = os.path.basename(font_file).lower()
    if any(k in name for k in ["ink", "comic", "segoe", "arial", "calibri", "cour", "georgia", "times", "consol", "trebuc"]):
        FONT_PATHS.append(font_file)

if not FONT_PATHS:
    FONT_PATHS = ["arial.ttf"]
print(f"Found {len(FONT_PATHS)} fonts for handwriting/text synthesis.")

# 3. Word vocabulary bank
COMMON_WORDS = [
    "cat", "dog", "sun", "sky", "run", "box", "red", "blue", "hand", "pen",
    "book", "tree", "fast", "slow", "good", "word", "text", "draw", "code",
    "alpha", "open", "read", "line", "page", "math", "test", "demo", "view",
    "learn", "write", "model", "train", "loss", "data", "image", "class",
    "digit", "apple", "house", "water", "light", "green", "black", "white",
    "small", "great", "night", "cloud", "paper", "smile", "quick", "clean",
    "happy", "smart", "hello", "world", "input", "start", "speed", "score",
    "0123", "4567", "8901", "2026", "ABC", "XYZ", "AI", "ML", "CNN", "RNN",
    "Python", "Tensor", "Alpha", "Robot", "Brain", "Vision", "Design", "Signal"
]

def generate_random_text():
    """Generates a random word or alphanumeric string up to MAX_LABEL_LEN chars."""
    if random.random() < 0.7:
        word = random.choice(COMMON_WORDS)
        # Randomly vary case
        case_type = random.random()
        if case_type < 0.35:
            word = word.upper()
        elif case_type < 0.7:
            word = word.lower()
        else:
            word = word.capitalize()
    else:
        length = random.randint(2, 6)
        word = "".join(random.choices(VOCAB, k=length))
    return word[:MAX_LABEL_LEN]

def render_word_image(text, font_path=None):
    """Renders text into a 32x128 grayscale handwritten/styled image with augmentations."""
    if font_path is None:
        font_path = random.choice(FONT_PATHS)
    
    font_size = random.randint(18, 24)
    try:
        font = ImageFont.truetype(font_path, font_size)
    except Exception:
        font = ImageFont.load_default()

    # Render on larger canvas first
    canvas_w = 200
    canvas_h = 60
    img = Image.new("L", (canvas_w, canvas_h), 0)
    draw = ImageDraw.Draw(img)

    # Get text size and draw
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    # Draw centered with slight jitter
    x_pos = max(5, (canvas_w - text_w) // 2 + random.randint(-5, 5))
    y_pos = max(5, (canvas_h - text_h) // 2 + random.randint(-3, 3))
    draw.text((x_pos, y_pos), text, font=font, fill=255)

    # Crop to content
    crop_bbox = img.getbbox()
    if crop_bbox:
        img = img.crop(crop_bbox)
    else:
        img = Image.new("L", (10, 10), 0)

    # Augmentations: random rotation/shear
    if random.random() < 0.6:
        angle = random.uniform(-8.0, 8.0)
        img = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)

    # Stroke thickness variation
    if random.random() < 0.4:
        img = img.filter(ImageFilter.MaxFilter(3))

    # Resize to fit within height 32, max width 128 preserving aspect ratio
    w, h = img.size
    scale = min(28.0 / max(1, h), 120.0 / max(1, w))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = img.resize((nw, nh), Image.Resampling.BICUBIC)

    # Paste onto standard 32x128 black image
    final_img = Image.new("L", (IMG_WIDTH, IMG_HEIGHT), 0)
    pos_x = random.randint(2, max(2, IMG_WIDTH - nw - 2))
    pos_y = (IMG_HEIGHT - nh) // 2 + random.randint(-1, 1)
    pos_y = max(0, min(IMG_HEIGHT - nh, pos_y))
    final_img.paste(resized, (pos_x, pos_y))

    # Convert to normalized numpy array
    arr = np.array(final_img, dtype=np.float32) / 255.0

    # Add slight noise
    if random.random() < 0.3:
        noise = np.random.normal(0, 0.02, arr.shape)
        arr = np.clip(arr + noise, 0.0, 1.0)

    return arr.reshape(IMG_HEIGHT, IMG_WIDTH, 1)

def encode_label(text, max_len=MAX_LABEL_LEN):
    """Encodes text string into fixed-length integer vector padded with -1."""
    encoded = [CHAR_TO_NUM[c] for c in text if c in CHAR_TO_NUM]
    pad_len = max_len - len(encoded)
    if pad_len > 0:
        encoded.extend([-1] * pad_len)
    return np.array(encoded[:max_len], dtype=np.int32)

def data_generator(batch_size=BATCH_SIZE):
    """Generator function yielding batches of (images, encoded_labels)."""
    while True:
        batch_images = np.zeros((batch_size, IMG_HEIGHT, IMG_WIDTH, 1), dtype=np.float32)
        batch_labels = np.zeros((batch_size, MAX_LABEL_LEN), dtype=np.int32)

        for i in range(batch_size):
            text = generate_random_text()
            img = render_word_image(text)
            label = encode_label(text)
            batch_images[i] = img
            batch_labels[i] = label

        yield batch_images, batch_labels

# 4. Build Dataset pipelines
train_dataset = tf.data.Dataset.from_generator(
    lambda: data_generator(BATCH_SIZE),
    output_signature=(
        tf.TensorSpec(shape=(BATCH_SIZE, IMG_HEIGHT, IMG_WIDTH, 1), dtype=tf.float32),
        tf.TensorSpec(shape=(BATCH_SIZE, MAX_LABEL_LEN), dtype=tf.int32)
    )
).prefetch(tf.data.AUTOTUNE)

val_dataset = tf.data.Dataset.from_generator(
    lambda: data_generator(BATCH_SIZE),
    output_signature=(
        tf.TensorSpec(shape=(BATCH_SIZE, IMG_HEIGHT, IMG_WIDTH, 1), dtype=tf.float32),
        tf.TensorSpec(shape=(BATCH_SIZE, MAX_LABEL_LEN), dtype=tf.int32)
    )
).prefetch(tf.data.AUTOTUNE)

# 5. Build and Compile CRNN Model
print("\nBuilding CRNN Model...")
if os.path.exists("crnn_word_model.keras"):
    print("Resuming from existing crnn_word_model.keras")
    model = tf.keras.models.load_model(
        "crnn_word_model.keras",
        custom_objects={"ctc_loss": ctc_loss},
    )
else:
    model = build_crnn_model(input_shape=(IMG_HEIGHT, IMG_WIDTH, 1))

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=ctc_loss
)
model.summary()

# 6. Evaluation Callback
class WordEvaluationCallback(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        test_samples = ["AI", "cat", "DOG", "Run", "HELLO", "hand", "123", "Code"]
        print(f"\n--- Epoch {epoch + 1} Sample Word Predictions ---")
        for word in test_samples:
            img = render_word_image(word).reshape(1, IMG_HEIGHT, IMG_WIDTH, 1)
            pred = self.model.predict(img, verbose=0)
            decoded = decode_predictions(pred)[0]
            status = "MATCH" if decoded == word else "DIFF"
            print(f"  Target: '{word}' -> Predicted: '{decoded}' [{status}]")
        print("--------------------------------------------------\n")

# 7. Train Model
print("\nStarting CRNN Word Model Training...")
model.fit(
    train_dataset,
    steps_per_epoch=STEPS_PER_EPOCH,
    epochs=EPOCHS,
    validation_data=val_dataset,
    validation_steps=VAL_STEPS,
    callbacks=[WordEvaluationCallback()]
)

# 8. Save Model
model.save("crnn_word_model.keras")
print("\nCRNN Word Model trained and saved successfully as 'crnn_word_model.keras'!")

