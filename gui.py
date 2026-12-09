from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
from PIL import Image, ImageTk

from compressor import compress_image, load_image, save_image


class WaveletCompressorGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Wavelet-Based Image Compression Engine")
        self.root.geometry("1040x640")

        self.original_arr: np.ndarray | None = None
        self.recon_arr: np.ndarray | None = None
        self.orig_photo: ImageTk.PhotoImage | None = None
        self.recon_photo: ImageTk.PhotoImage | None = None

        self._build_controls()
        self._build_image_panels()
        self._build_status_bar()

    def _build_controls(self) -> None:
        ctrl = ttk.Frame(self.root, padding=10)
        ctrl.pack(fill=tk.X)

        ttk.Button(ctrl, text="Load Image", command=self.on_load).grid(row=0, column=0, padx=4)

        ttk.Label(ctrl, text="Wavelet:").grid(row=0, column=1, padx=(12, 4))
        self.wavelet_var = tk.StringVar(value="bior4.4")
        ttk.Combobox(
            ctrl,
            textvariable=self.wavelet_var,
            values=["haar", "db2", "db4", "sym4", "bior4.4"],
            width=10,
            state="readonly",
        ).grid(row=0, column=2, padx=4)

        ttk.Label(ctrl, text="Levels:").grid(row=0, column=3, padx=(12, 4))
        self.level_var = tk.IntVar(value=3)
        ttk.Spinbox(ctrl, from_=1, to=6, textvariable=self.level_var, width=5).grid(row=0, column=4, padx=4)

        ttk.Label(ctrl, text="Target Ratio:").grid(row=0, column=5, padx=(12, 4))
        self.ratio_var = tk.DoubleVar(value=10.0)
        ttk.Entry(ctrl, textvariable=self.ratio_var, width=7).grid(row=0, column=6, padx=4)

        ttk.Label(ctrl, text="Quant Step:").grid(row=0, column=7, padx=(12, 4))
        self.qstep_var = tk.DoubleVar(value=0.0)
        ttk.Entry(ctrl, textvariable=self.qstep_var, width=7).grid(row=0, column=8, padx=4)

        self.gray_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(ctrl, text="Grayscale", variable=self.gray_var).grid(row=0, column=9, padx=(10, 4))

        ttk.Button(ctrl, text="Compress", command=self.on_compress).grid(row=0, column=10, padx=(12, 4))
        ttk.Button(ctrl, text="Save Output", command=self.on_save).grid(row=0, column=11, padx=4)

    def _build_image_panels(self) -> None:
        panels = ttk.Frame(self.root, padding=10)
        panels.pack(fill=tk.BOTH, expand=True)

        left_box = ttk.LabelFrame(panels, text="Original Image", padding=8)
        left_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))
        self.orig_label = ttk.Label(left_box, anchor=tk.CENTER)
        self.orig_label.pack(fill=tk.BOTH, expand=True)

        right_box = ttk.LabelFrame(panels, text="Reconstructed Image", padding=8)
        right_box.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(6, 0))
        self.recon_label = ttk.Label(right_box, anchor=tk.CENTER)
        self.recon_label.pack(fill=tk.BOTH, expand=True)

    def _build_status_bar(self) -> None:
        self.status_var = tk.StringVar(value="Load an image to begin.")
        status = ttk.Label(self.root, textvariable=self.status_var, padding=(10, 6), relief=tk.SUNKEN, anchor=tk.W)
        status.pack(fill=tk.X, side=tk.BOTTOM)

    def _to_display_photo(self, arr: np.ndarray, max_dim: int = 460) -> ImageTk.PhotoImage:
        uint8_arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
        img = Image.fromarray(uint8_arr)
        img.thumbnail((max_dim, max_dim))
        return ImageTk.PhotoImage(img)

    def on_load(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select an Image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All Files", "*.*")],
        )
        if not file_path:
            return
        try:
            self.original_arr = load_image(file_path, grayscale=self.gray_var.get())
            self.recon_arr = None
            self.orig_photo = self._to_display_photo(self.original_arr)
            self.orig_label.configure(image=self.orig_photo)
            self.recon_label.configure(image="")
            self.status_var.set(f"Loaded {Path(file_path).name} — shape {self.original_arr.shape}")
        except Exception as exc:
            messagebox.showerror("Load Error", str(exc))

    def on_compress(self) -> None:
        if self.original_arr is None:
            messagebox.showwarning("No Image", "Please load an image first.")
            return
        try:
            ratio = float(self.ratio_var.get())
            qstep = float(self.qstep_var.get())
            level = int(self.level_var.get())
            wavelet = self.wavelet_var.get()

            recon, stats = compress_image(
                self.original_arr,
                wavelet=wavelet,
                level=level,
                target_ratio=ratio,
                quant_step=qstep,
            )
            self.recon_arr = recon
            self.recon_photo = self._to_display_photo(self.recon_arr)
            self.recon_label.configure(image=self.recon_photo)

            self.status_var.set(
                f"Ratio: {stats['compression_ratio']:.2f}x (target {ratio:.1f}x) | "
                f"PSNR: {stats['psnr_db']:.2f} dB | MSE: {stats['mse']:.2f} | "
                f"Non-zero: {stats['nonzero_coeff_pct']:.2f}% | Threshold: {stats['threshold']:.2f}"
            )
        except Exception as exc:
            messagebox.showerror("Compression Error", str(exc))

    def on_save(self) -> None:
        if self.recon_arr is None:
            messagebox.showwarning("Nothing to Save", "Compress an image before saving.")
            return
        out_path = filedialog.asksaveasfilename(
            title="Save Reconstructed Image",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp")],
        )
        if not out_path:
            return
        try:
            save_image(self.recon_arr, out_path)
            self.status_var.set(f"Saved reconstructed image to {out_path}")
        except Exception as exc:
            messagebox.showerror("Save Error", str(exc))


def main() -> None:
    root = tk.Tk()
    WaveletCompressorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()