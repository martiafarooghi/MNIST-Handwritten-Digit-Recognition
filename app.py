"""MNIST desktop demonstration: draw or upload a single digit, then classify it."""

import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageDraw, ImageOps, ImageTk

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
CANVAS_SIZE = 280
BRUSH_SIZE = 20


def light_digit_on_dark(image):
    """Use border brightness to detect whether an image needs inversion."""
    gray = image.convert("L")
    a = np.asarray(gray)
    border = np.concatenate([a[0, :], a[-1, :], a[:, 0], a[:, -1]])
    if np.median(border) > 127:
        gray = ImageOps.invert(gray)
    return gray


def prepare_digit(image):
    """Crop, fit into 20x20, center by intensity and normalize to [0, 1]."""
    gray = light_digit_on_dark(image)
    a = np.asarray(gray)
    mask = a > 20
    if not mask.any():
        raise ValueError("Please draw or upload a visible digit first.")

    ys, xs = np.where(mask)
    cropped = gray.crop((int(xs.min()), int(ys.min()),
                         int(xs.max()) + 1, int(ys.max()) + 1))
    w, h = cropped.size
    scale = 20 / max(w, h)
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    resized = cropped.resize(new_size, Image.Resampling.LANCZOS)

    digit = Image.new("L", (28, 28), 0)
    digit.paste(resized, ((28 - new_size[0]) // 2, (28 - new_size[1]) // 2))

    values = np.asarray(digit, dtype=np.float32)
    total = values.sum()
    if total == 0:
        raise ValueError("The image is empty after preprocessing.")
    yy, xx = np.indices(values.shape)
    dx = round(13.5 - float((xx * values).sum() / total))
    dy = round(13.5 - float((yy * values).sum() / total))
    centered = Image.new("L", (28, 28), 0)
    centered.paste(digit, (dx, dy))  # no wrapping at image boundaries
    normalized = np.asarray(centered, dtype=np.float32) / 255.0
    return centered, normalized


class DigitApp:
    def __init__(self, root):
        self.root = root
        root.title("MNIST | Handwritten Digit Recognition")
        root.geometry("940x665")
        root.minsize(880, 625)
        root.configure(bg="#eff3f8")

        with (MODELS_DIR / "model_info.json").open(encoding="utf-8") as f:
            info = json.load(f)

        final_label = f"Final model - {info['model_name']}"
        self.specs = {
            final_label: (info["model_type"], ROOT_DIR / info["model_path"]),
            "KNN": ("KNN", MODELS_DIR / "knn_model.joblib"),
            "ANN": ("ANN", MODELS_DIR / "ann_model.keras"),
            "CNN": ("CNN", MODELS_DIR / "cnn_model.keras"),
        }
        self.loaded_models = {}
        self.model_choice = tk.StringVar(value=final_label)
        self.status = tk.StringVar(value="Ready. Draw one digit from 0 to 9.")
        self.result = tk.StringVar(value="-")
        self.confidence = tk.StringVar(value="Model confidence: -")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.last_point = None
        self.canvas_photo = None
        self.preview_photo = None

        style = ttk.Style(root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("TFrame", background="white")
        style.configure("TLabel", background="white", foreground="#23334a",
                        font=("Segoe UI", 10))
        style.configure("TButton", padding=7, font=("Segoe UI", 10))
        style.configure("Accent.TButton", background="#2459c4", foreground="white")
        style.map("Accent.TButton", background=[("active", "#19459f"),
                                                ("disabled", "#8595b2")])
        style.configure("Horizontal.TProgressbar", background="#2459c4",
                        troughcolor="#e8edf4")

        header = tk.Frame(root, bg="#132640", padx=22, pady=14)
        header.pack(fill="x")
        tk.Label(header, text="Handwritten Digit Recognition", bg="#132640",
                 fg="white", font=("Segoe UI", 19, "bold")).pack(anchor="w")
        tk.Label(header, text="MNIST  |  KNN  /  ANN  /  CNN", bg="#132640",
                 fg="#c2d3ed", font=("Segoe UI", 10)).pack(anchor="w")

        body = tk.Frame(root, bg="#eff3f8", padx=16, pady=14)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=0)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)
        left = ttk.Frame(body, padding=15)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        right = ttk.Frame(body, padding=15)
        right.grid(row=0, column=1, sticky="nsew")

        ttk.Label(left, text="1. Draw or upload a digit",
                  font=("Segoe UI", 13, "bold")).pack(anchor="w", pady=(0, 8))
        ttk.Label(left, text="Use the mouse to write one digit (0-9).").pack(anchor="w")
        self.canvas = tk.Canvas(left, width=CANVAS_SIZE, height=CANVAS_SIZE,
                                bg="black", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(pady=10)
        self.canvas_item = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas.bind("<Button-1>", self.start_draw)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonRelease-1>", self.end_draw)
        self.refresh_canvas()

        buttons = ttk.Frame(left)
        buttons.pack(fill="x", pady=(0, 8))
        ttk.Button(buttons, text="Clear", command=self.clear).pack(side="left", fill="x", expand=True, padx=(0, 4))
        ttk.Button(buttons, text="Upload image", command=self.upload).pack(side="left", fill="x", expand=True, padx=(4, 0))

        ttk.Label(left, text="Select model").pack(anchor="w", pady=(4, 3))
        choice = ttk.Combobox(left, textvariable=self.model_choice,
                              values=list(self.specs), state="readonly", width=34)
        choice.pack(fill="x")
        choice.bind("<<ComboboxSelected>>", self.model_changed)
        self.predict_button = ttk.Button(left, text="Recognize digit", style="Accent.TButton", command=self.predict)
        self.predict_button.pack(fill="x", pady=(10, 0))

        ttk.Label(right, text="2. Prediction results", font=("Segoe UI", 13, "bold")).pack(anchor="w")
        top = ttk.Frame(right)
        top.pack(fill="x", pady=(7, 6))
        result_box = ttk.Frame(top)
        result_box.pack(side="left", fill="x", expand=True)
        ttk.Label(result_box, text="Predicted digit").pack(anchor="w")
        ttk.Label(result_box, textvariable=self.result, font=("Segoe UI", 45, "bold"), foreground="#2459c4").pack(anchor="w")
        ttk.Label(result_box, textvariable=self.confidence).pack(anchor="w")
        preview_box = ttk.Frame(top)
        preview_box.pack(side="right", padx=(8, 0))
        ttk.Label(preview_box, text="28 x 28 model input").pack()
        self.preview = ttk.Label(preview_box)
        self.preview.pack(pady=(3, 0))
        self.update_preview(Image.new("L", (28, 28), 0))

        ttk.Separator(right).pack(fill="x", pady=7)
        ttk.Label(right, text="Class scores", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 3))
        scores_frame = ttk.Frame(right)
        scores_frame.pack(fill="x")
        scores_frame.columnconfigure(1, weight=1)
        self.score_bars = []
        self.score_labels = []
        for digit in range(10):
            ttk.Label(scores_frame, text=str(digit), width=3).grid(row=digit, column=0, sticky="w", pady=1)
            bar = ttk.Progressbar(scores_frame, maximum=100, mode="determinate")
            bar.grid(row=digit, column=1, sticky="ew", padx=(3, 8), pady=1)
            label = ttk.Label(scores_frame, text="-", width=8, anchor="e")
            label.grid(row=digit, column=2, sticky="e", pady=1)
            self.score_bars.append(bar)
            self.score_labels.append(label)
        ttk.Label(right, text="Scores are model estimates, not guaranteed probabilities of correctness.", wraplength=460, foreground="#68778a").pack(anchor="w", pady=(9, 0))

        tk.Label(root, textvariable=self.status, bg="#132640", fg="white", anchor="w", padx=16, pady=8, font=("Segoe UI", 10)).pack(fill="x", side="bottom")

    def refresh_canvas(self):
        self.canvas_photo = ImageTk.PhotoImage(self.image)
        self.canvas.itemconfigure(self.canvas_item, image=self.canvas_photo)

    def update_preview(self, image):
        enlarged = image.resize((98, 98), Image.Resampling.NEAREST)
        self.preview_photo = ImageTk.PhotoImage(enlarged)
        self.preview.configure(image=self.preview_photo)

    def reset_results(self):
        self.result.set("-")
        self.confidence.set("Model confidence: -")
        self.update_preview(Image.new("L", (28, 28), 0))
        for bar, label in zip(self.score_bars, self.score_labels):
            bar["value"] = 0
            label.configure(text="-")

    def start_draw(self, event):
        self.reset_results()
        self.last_point = (event.x, event.y)
        r = BRUSH_SIZE // 2
        ImageDraw.Draw(self.image).ellipse((event.x-r, event.y-r, event.x+r, event.y+r), fill=255)
        self.refresh_canvas()
        self.status.set("Drawing. Click Recognize digit when finished.")

    def draw(self, event):
        if self.last_point is None:
            self.start_draw(event)
            return
        draw = ImageDraw.Draw(self.image)
        draw.line((self.last_point, (event.x, event.y)), fill=255, width=BRUSH_SIZE)
        r = BRUSH_SIZE // 2
        draw.ellipse((event.x-r, event.y-r, event.x+r, event.y+r), fill=255)
        self.last_point = (event.x, event.y)
        self.refresh_canvas()

    def end_draw(self, _event):
        self.last_point = None

    def clear(self):
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.last_point = None
        self.refresh_canvas()
        self.reset_results()
        self.status.set("Canvas cleared. Draw a new digit.")

    def upload(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.webp"), ("All files", "*.*")])
        if not path:
            return
        try:
            with Image.open(path) as source:
                rgba = ImageOps.exif_transpose(source).convert("RGBA")
                background = Image.new("RGBA", rgba.size, "white")
                background.alpha_composite(rgba)
                gray = light_digit_on_dark(background)
            resized = ImageOps.contain(gray, (CANVAS_SIZE, CANVAS_SIZE), Image.Resampling.LANCZOS)
            self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
            self.image.paste(resized, ((CANVAS_SIZE-resized.width)//2, (CANVAS_SIZE-resized.height)//2))
            self.refresh_canvas()
            self.reset_results()
            self.status.set(f"Image loaded: {Path(path).name}")
        except Exception as exc:
            messagebox.showerror("Image error", str(exc))

    def model_changed(self, _event):
        self.reset_results()
        self.status.set(f"Selected: {self.model_choice.get()}")

    def get_model(self, kind, path):
        if not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}\nRun the model-saving cell in your notebook first.")
        if path not in self.loaded_models:
            if kind == "KNN":
                import joblib
                self.loaded_models[path] = joblib.load(path)
            else:
                from tensorflow import keras
                self.loaded_models[path] = keras.models.load_model(path, compile=False)
        return self.loaded_models[path]

    def predict(self):
        try:
            preview, values = prepare_digit(self.image)
        except ValueError as exc:
            messagebox.showwarning("Empty input", str(exc))
            return
        self.update_preview(preview)
        self.predict_button.state(["disabled"])
        self.status.set("Loading model and recognizing digit...")
        self.root.update_idletasks()
        try:
            kind, path = self.specs[self.model_choice.get()]
            model = self.get_model(kind, path)
            if kind == "KNN":
                scores = np.zeros(10, dtype=float)
                scores[np.asarray(model.classes_, dtype=int)] = model.predict_proba(values.reshape(1, 784))[0]
            else:
                batch = values.reshape(1, 28, 28, 1) if kind == "CNN" else values.reshape(1, 784)
                scores = np.asarray(model.predict(batch, verbose=0)[0])
            predicted = int(np.argmax(scores))
            self.result.set(str(predicted))
            self.confidence.set(f"Model confidence: {scores[predicted]*100:.2f}%")
            for i, (bar, label) in enumerate(zip(self.score_bars, self.score_labels)):
                percentage = float(scores[i] * 100)
                bar["value"] = percentage
                label.configure(text=f"{percentage:.2f}%")
            self.status.set(f"Prediction complete | {self.model_choice.get()}")
        except Exception as exc:
            self.reset_results()
            self.status.set("Prediction failed. Check the error message.")
            messagebox.showerror("Prediction error", str(exc))
        finally:
            self.predict_button.state(["!disabled"])


if __name__ == "__main__":
    root = tk.Tk()
    try:
        app = DigitApp(root)
    except Exception as exc:
        messagebox.showerror("Startup error", f"{exc}\n\nMake sure app.py is in the project folder and the models have been saved.")
        root.destroy()
    else:
        root.mainloop()
