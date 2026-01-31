"""
Visor minimalista para archivos .antiAI
"""

import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np

from antiai import AntiAIDecoder


class AntiAIViewer:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("AntiAI Viewer")
        self.root.configure(bg="#1a1a1a")
        self.root.geometry("800x600")

        # Canvas para la imagen
        self.canvas = tk.Canvas(
            self.root,
            bg="#1a1a1a",
            highlightthickness=0
        )
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        # Botón abrir
        self.btn_open = tk.Button(
            self.root,
            text="Abrir .antiAI",
            command=self.open_file,
            bg="#2d2d2d",
            fg="#ffffff",
            activebackground="#3d3d3d",
            activeforeground="#ffffff",
            border=0,
            padx=20,
            pady=10,
            font=("Helvetica", 11)
        )
        self.btn_open.pack(pady=(0, 20))

        self.photo = None
        self.decoder = AntiAIDecoder(verify_integrity=True)

    def open_file(self):
        path = filedialog.askopenfilename(
            filetypes=[("AntiAI files", "*.antiAI"), ("All files", "*.*")]
        )
        if path:
            self.load_image(path)

    def load_image(self, path: str):
        # Decodificar archivo .antiAI
        image_array, metadata = self.decoder.decode(path)

        # Convertir numpy array a PIL Image
        image = Image.fromarray(image_array.astype(np.uint8))

        # Escalar para ajustar al canvas
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()

        if canvas_w > 1 and canvas_h > 1:
            ratio = min(canvas_w / image.width, canvas_h / image.height)
            new_size = (int(image.width * ratio), int(image.height * ratio))
            image = image.resize(new_size, Image.Resampling.LANCZOS)

        # Mostrar
        self.photo = ImageTk.PhotoImage(image)
        self.canvas.delete("all")
        self.canvas.create_image(
            canvas_w // 2,
            canvas_h // 2,
            image=self.photo,
            anchor=tk.CENTER
        )

        # Actualizar título con info del autor
        author = metadata.author.name if metadata.author else "Desconocido"
        self.root.title(f"AntiAI Viewer - {author}")

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    viewer = AntiAIViewer()
    viewer.run()
