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

        self.button_predict = tk.Button(
            self.root, text="Předpovědět", command=self.predict
        )
        self.button_predict.pack()

        self.button_clear = tk.Button(
            self.root, text="Smazat", command=self.clear
        )
        self.button_clear.pack()

        self.image = Image.new("L", (280, 280), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.canvas.bind("<B1-Motion>", self.paint)

        self.root.mainloop()

    def paint(self, event):
        x1, y1 = event.x - 8, event.y - 8
        x2, y2 = event.x + 8, event.y + 8

        self.canvas.create_oval(x1, y1, x2, y2, fill="black", width=8)
        self.draw.ellipse([x1, y1, x2, y2], fill="black")

    def clear(self):
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, 280, 280], fill="white")

    def predict(self):
        if self.image.getextrema() == (255, 255):
            messagebox.showinfo("Prázdné plátno", "Nejdřív nakresli číslici.")
            return

        small = self.image.resize((28, 28))
        small = ImageOps.invert(small)
        small = np.array(small).astype("float32") / 255
        small = small.reshape(1, 28, 28, 1)

        probabilities = self.model.predict(small, verbose=0)[0]
        number = int(np.argmax(probabilities))
        confidence = f"{probabilities[number]:.1%}".replace(".", ",").replace("%", " %")
        result = f"Předpovězená číslice: {number}\nJistota modelu: {confidence}"

        print(result)
        messagebox.showinfo("Výsledek", result)
