import tkinter as tk
from tkinter import messagebox

import numpy as np
from PIL import Image, ImageDraw, ImageOps


class DrawApp:
    def __init__(self, model):
        self.model = model
        self.root = tk.Tk()
        self.root.title("Nakresli číslici")

        self.canvas = tk.Canvas(self.root, width=280, height=280, bg="white")
        self.canvas.pack()
        self.image = Image.new("L", (280, 280), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.last_point = None

        self.canvas.bind("<Button-1>", self.start_stroke)
        self.canvas.bind("<B1-Motion>", self.paint)
        tk.Button(self.root, text="Předpovědět", command=self.predict).pack()
        tk.Button(self.root, text="Smazat", command=self.clear).pack()
        self.root.mainloop()

    def start_stroke(self, event):
        x, y = event.x, event.y
        bounds = (x - 8, y - 8, x + 8, y + 8)
        self.canvas.create_oval(*bounds, fill="black", outline="")
        self.draw.ellipse(bounds, fill="black")
        self.last_point = (x, y)

    def paint(self, event):
        if self.last_point is None:
            self.start_stroke(event)
            return
        x, y = event.x, event.y
        points = (*self.last_point, x, y)
        self.canvas.create_line(*points, fill="black", width=16, capstyle=tk.ROUND)
        self.draw.line(points, fill="black", width=16)
        self.last_point = (x, y)

    def clear(self):
        self.canvas.delete("all")
        self.image.paste("white", (0, 0, 280, 280))
        self.last_point = None

    def predict(self):
        small = ImageOps.invert(self.image).resize((28, 28), Image.Resampling.LANCZOS)
        pixels = np.asarray(small, dtype="float32") / 255
        prediction = self.model.predict(pixels.reshape(1, 28, 28, 1), verbose=0)
        number = int(np.argmax(prediction[0]))
        print(f"Předpovězená číslice: {number}")
        messagebox.showinfo("Výsledek", f"Předpovězená číslice: {number}")
