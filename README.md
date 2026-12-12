# Wavelet-Based Image Compression Engine

## Project Overview

This project implements a wavelet-based image compression engine using the Discrete Wavelet Transform (DWT). It compresses images by transforming image data into wavelet coefficients, applying quantization to reduce less important information, and reconstructing the compressed image using the inverse wavelet transform.

The project demonstrates the balance between image quality and compression efficiency.

## Objectives

- Implement 2D Discrete Wavelet Transform (DWT).
- Apply quantization to wavelet coefficients.
- Reconstruct compressed images using inverse DWT.
- Compare original and reconstructed images.
- Calculate compression ratio and Peak Signal-to-Noise Ratio (PSNR).
- Provide an interface for image compression and evaluation.

## Technologies Used

- Python
- NumPy
- PyWavelets
- Pillow (PIL)
- Matplotlib
- Tkinter (if used in the GUI)

## Main Features

- Image loading and processing.
- Wavelet-based image decomposition.
- Coefficient quantization.
- Image reconstruction.
- Compression ratio calculation.
- PSNR-based image quality evaluation.
- Graphical user interface for image compression (if implemented).

## Project Structure

```text
Wavelet-Image-Compression/
│
├── compressor.py
├── evaluate.py
├── gui.py
├── requirements.txt
├── README.md
└── sample_images/
```

*Note: Adjust the file structure above to match your actual project files.*

## How to Install

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

Navigate to the project directory:

```bash
cd Wavelet-Image-Compression
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

Run the compression engine:

```bash
python compressor.py
```

Run the evaluation:

```bash
python evaluate.py
```

Run the graphical interface (if available):

```bash
python gui.py
```

## Evaluation Metrics

### 1. Compression Ratio

Measures the reduction in image storage size after compression.

### 2. Peak Signal-to-Noise Ratio (PSNR)

Measures the quality difference between the original image and the reconstructed image. A higher PSNR generally indicates better reconstructed image quality.

## Real-World Applications

- Medical image storage.
- Digital cinema.
- Satellite imagery.
- Digital image archiving.
- Multimedia applications.

## Conclusion

The Wavelet-Based Image Compression Engine demonstrates how Discrete Wavelet Transform and quantization can reduce image storage requirements while preserving visual quality. The project evaluates compression performance using compression ratio and PSNR.