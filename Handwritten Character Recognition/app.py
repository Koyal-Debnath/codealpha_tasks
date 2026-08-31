import tkinter as tk
from tkinter import ttk
import os
import numpy as np
from PIL import Image, ImageDraw
from tensorflow.keras.models import load_model

from crnn_model import decode_predictions, ctc_loss

# 1. Load trained models
models = {}

# Character Model (EMNIST Balanced 47 classes)
if os.path.exists("emnist_character_model.keras"):
    try:
        models["Characters (EMNIST)"] = load_model("emnist_character_model.keras")
        print("EMNIST Character Model loaded successfully.")
    except Exception as e:
        print("Warning: Could not load EMNIST character model:", e)

# Digit Model (MNIST 10 classes)
if os.path.exists("handwritten_character_model.keras"):
    try:
        models["Digits (MNIST)"] = load_model("handwritten_character_model.keras")
        print("MNIST Digit Model loaded successfully.")
    except Exception as e:
        print("Warning: Could not load MNIST digit model:", e)

# CRNN Word Model
if os.path.exists("crnn_word_model.keras"):
    try:
        models["Words / Text (CRNN)"] = load_model("crnn_word_model.keras", custom_objects={"ctc_loss": ctc_loss})
        print("CRNN Word Model loaded successfully.")
    except Exception as e:
        print("Warning: Could not load CRNN word model:", e)

# EMNIST Balanced 47 classes
label_map = {
    index: label
    for index, label in enumerate(
        "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"
    )
}

# 2. GUI Setup
root = tk.Tk()
root.title("Handwritten Recognition System (Characters & Words)")
root.geometry("560x720")
root.configure(bg="#1e1e2e")
root.resizable(False, False)

# Title
title = tk.Label(
    root,
    text="Handwritten Recognition",
    font=("Helvetica", 18, "bold"),
    fg="#cdd6f4",
    bg="#1e1e2e"
)
title.pack(pady=(14, 4))

# Subtitle / Mode prompt
subtitle = tk.Label(
    root,
    text="Draw in the canvas below, then click Predict:",
    font=("Helvetica", 11),
    fg="#a6adc8",
    bg="#1e1e2e"
)
subtitle.pack(pady=(0, 10))

# Frame for Canvas
CANVAS_WIDTH = 420
CANVAS_HEIGHT = 220
BRUSH_WIDTH = 16

canvas_frame = tk.Frame(root, bg="#313244", bd=2, relief="groove")
canvas_frame.pack()

canvas = tk.Canvas(
    canvas_frame,
    width=CANVAS_WIDTH,
    height=CANVAS_HEIGHT,
    bg="black",
    cursor="crosshair",
    highlightthickness=0
)
canvas.pack()

drawing = Image.new("L", (CANVAS_WIDTH, CANVAS_HEIGHT), 0)
draw_img = ImageDraw.Draw(drawing)

last_x, last_y = None, None

def on_button_press(event):
    global last_x, last_y
    last_x, last_y = event.x, event.y
    r = BRUSH_WIDTH // 2
    canvas.create_oval(event.x - r, event.y - r, event.x + r, event.y + r, fill="white", outline="white")
    draw_img.ellipse([event.x - r, event.y - r, event.x + r, event.y + r], fill=255)

def draw(event):
    global last_x, last_y
    x, y = event.x, event.y
    r = BRUSH_WIDTH // 2

    if last_x is not None and last_y is not None:
        canvas.create_line(
            last_x, last_y, x, y,
            width=BRUSH_WIDTH,
            fill="white",
            capstyle=tk.ROUND,
            smooth=True
        )
        draw_img.line([(last_x, last_y), (x, y)], fill=255, width=BRUSH_WIDTH)
        draw_img.ellipse([x - r, y - r, x + r, y + r], fill=255)

    last_x, last_y = x, y

def on_button_release(event):
    global last_x, last_y
    last_x, last_y = None, None

canvas.bind("<Button-1>", on_button_press)
canvas.bind("<B1-Motion>", draw)
canvas.bind("<ButtonRelease-1>", on_button_release)

def clear_canvas():
    global drawing, draw_img, last_x, last_y
    canvas.delete("all")
    drawing = Image.new("L", (CANVAS_WIDTH, CANVAS_HEIGHT), 0)
    draw_img = ImageDraw.Draw(drawing)
    last_x, last_y = None, None
    result_label.config(text="Prediction: -", fg="#cdd6f4")
    details_label.config(text="")

# Model Selector
controls_frame = tk.Frame(root, bg="#1e1e2e")
controls_frame.pack(pady=12)

available_modes = list(models.keys())
if not available_modes:
    available_modes = ["Characters (EMNIST)"]

mode_var = tk.StringVar(value=available_modes[0])

def select_model(*_args):
    clear_canvas()

mode_label = tk.Label(controls_frame, text="Recognition Mode: ", font=("Helvetica", 11), fg="#cdd6f4", bg="#1e1e2e")
mode_label.pack(side="left", padx=5)

mode_menu = ttk.Combobox(controls_frame, textvariable=mode_var, values=available_modes, state="readonly", width=24)
mode_menu.pack(side="left", padx=5)
mode_var.trace_add("write", select_model)

def preprocess_single_character():
    """Preprocess canvas drawing for 28x28 single character/digit CNN."""
    image = drawing.copy()
    bbox = image.getbbox()
    if not bbox:
        return None

    cropped = image.crop(bbox)
    w, h = cropped.size

    scale = 20.0 / max(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cropped.resize((new_w, new_h), Image.Resampling.BICUBIC)

    centered = Image.new("L", (28, 28), 0)
    pos_x = (28 - new_w) // 2
    pos_y = (28 - new_h) // 2
    centered.paste(resized, (pos_x, pos_y))

    arr = np.asarray(centered, dtype="float32") / 255.0
    return arr.reshape(1, 28, 28, 1)

def preprocess_word_sequence():
    """Preprocess canvas drawing for 32x128 CRNN word recognition."""
    image = drawing.copy()
    bbox = image.getbbox()
    if not bbox:
        return None

    cropped = image.crop(bbox)
    w, h = cropped.size

    scale = min(28.0 / max(1, h), 120.0 / max(1, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cropped.resize((new_w, new_h), Image.Resampling.BICUBIC)

    centered = Image.new("L", (128, 32), 0)
    pos_x = (128 - new_w) // 2
    pos_y = (32 - new_h) // 2
    centered.paste(resized, (pos_x, pos_y))

    arr = np.asarray(centered, dtype="float32") / 255.0
    return arr.reshape(1, 32, 128, 1)

def predict():
    active_mode = mode_var.get()
    
    # Reload model if newly created
    if active_mode == "Words / Text (CRNN)" and "Words / Text (CRNN)" not in models and os.path.exists("crnn_word_model.keras"):
        try:
            models["Words / Text (CRNN)"] = load_model("crnn_word_model.keras", custom_objects={"ctc_loss": ctc_loss})
        except Exception:
            pass

    if active_mode == "Words / Text (CRNN)":
        input_data = preprocess_word_sequence()
        if input_data is None:
            result_label.config(text="Please write a word first!", fg="#f38ba8")
            details_label.config(text="")
            return

        if "Words / Text (CRNN)" not in models:
            result_label.config(text="CRNN model not found or still training!", fg="#f38ba8")
            return

        raw_pred = models["Words / Text (CRNN)"].predict(input_data, verbose=0)
        decoded = decode_predictions(raw_pred)[0]

        if decoded:
            result_label.config(text=f"Prediction: \"{decoded}\"", fg="#a6e3a1")
            details_label.config(text="Sequence recognized via Convolutional Recurrent Network (CRNN + CTC)")
        else:
            result_label.config(text="Prediction: (unclear)", fg="#f9e2af")
            details_label.config(text="Try writing more clearly or with thicker strokes.")

    else:
        input_data = preprocess_single_character()
        if input_data is None:
            result_label.config(text="Please draw first!", fg="#f38ba8")
            details_label.config(text="")
            return

        if active_mode not in models:
            result_label.config(text="Model not found!", fg="#f38ba8")
            return

        predictions = models[active_mode].predict(input_data, verbose=0)[0]
        top_indices = np.argsort(predictions)[::-1][:3]
        top_idx = top_indices[0]
        top_prob = predictions[top_idx] * 100

        if active_mode == "Digits (MNIST)":
            top_label = str(top_idx)
            result_label.config(text=f"Prediction: {top_label}  ({top_prob:.1f}%)", fg="#a6e3a1")
            details_label.config(
                text=f"Alternatives: #{top_indices[1]} ({predictions[top_indices[1]]*100:.1f}%), #{top_indices[2]} ({predictions[top_indices[2]]*100:.1f}%)"
            )
        else:
            top_label = label_map.get(top_idx, "?")
            result_label.config(text=f"Prediction: '{top_label}'  ({top_prob:.1f}%)", fg="#a6e3a1")
            alt1 = label_map.get(top_indices[1], "?")
            alt2 = label_map.get(top_indices[2], "?")
            details_label.config(
                text=f"Top Candidates: 1. '{top_label}' ({top_prob:.1f}%)   2. '{alt1}' ({predictions[top_indices[1]]*100:.1f}%)   3. '{alt2}' ({predictions[top_indices[2]]*100:.1f}%)"
            )

# Buttons
btn_frame = tk.Frame(root, bg="#1e1e2e")
btn_frame.pack(pady=10)

predict_button = tk.Button(
    btn_frame,
    text="🔍 Predict",
    font=("Helvetica", 12, "bold"),
    bg="#89b4fa",
    fg="#11111b",
    activebackground="#b4befe",
    padx=18,
    pady=6,
    relief="flat",
    cursor="hand2",
    command=predict
)
predict_button.pack(side="left", padx=8)

clear_button = tk.Button(
    btn_frame,
    text="🗑️ Clear",
    font=("Helvetica", 12, "bold"),
    bg="#45475a",
    fg="#cdd6f4",
    activebackground="#585b70",
    padx=18,
    pady=6,
    relief="flat",
    cursor="hand2",
    command=clear_canvas
)
clear_button.pack(side="left", padx=8)

# Output Display
result_label = tk.Label(
    root,
    text="Prediction: -",
    font=("Helvetica", 20, "bold"),
    fg="#cdd6f4",
    bg="#1e1e2e"
)
result_label.pack(pady=(12, 4))

details_label = tk.Label(
    root,
    text="",
    font=("Helvetica", 10),
    fg="#9399b2",
    bg="#1e1e2e"
)
details_label.pack(pady=(0, 16))

if __name__ == "__main__":
    root.mainloop()
