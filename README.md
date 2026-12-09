# 🛰️ SatelliteVision
### A Comparative Study of Deep Learning Models for Enhancing Low-Resolution Satellite Images

## 📌 Project Overview

SatelliteVision is a deep learning-based project that focuses on enhancing low-resolution satellite images using image super-resolution techniques.

Satellite images are widely used in agriculture, urban planning, environmental monitoring and disaster management. However, low-resolution images may lack important details, making accurate analysis difficult.

This project explores and compares deep learning models to improve satellite image quality, enhance visual details and increase image resolution.

## 🎯 Objectives

- To study and implement deep learning-based image super-resolution techniques.
- To enhance low-resolution satellite images.
- To compare the performance of different deep learning models.
- To evaluate image quality using standard performance metrics.
- To identify a suitable model for satellite image enhancement.

## 📂 Dataset

**EuroSAT Dataset**

- Total Images: 27,000
- Image Type: RGB
- Image Format: JPEG
- Original Image Resolution: 64 × 64 pixels

The EuroSAT dataset contains satellite images representing different land-use and land-cover categories.

The dataset is used for training and evaluating the super-resolution models.

## 🧠 Deep Learning Models

The project explores multiple deep learning architectures for image super-resolution.

### 1. SRCNN (Super-Resolution Convolutional Neural Network)

SRCNN is a convolutional neural network that learns to reconstruct high-resolution images from low-resolution inputs.

### 2. ESRGAN (Enhanced Super-Resolution Generative Adversarial Network)

ESRGAN is a generative adversarial network designed to generate realistic high-resolution images with improved texture and visual details.

### 3. EDSR (Enhanced Deep Super-Resolution Network)

EDSR is another deep learning architecture studied for image super-resolution, focusing on improving reconstruction quality.

## ⚙️ Project Workflow

1. Dataset collection using EuroSAT.
2. Image preprocessing and preparation.
3. Generation of low-resolution images from original images.
4. Training deep learning models.
5. Super-resolution image reconstruction.
6. Evaluation using performance metrics.
7. Comparative analysis of model performance.
8. Selection of a suitable model.

## 📊 Evaluation Metrics

The models are evaluated using the following metrics:

| Metric | Purpose |
|---|---|
| MSE | Measures the average squared difference between images. |
| PSNR | Measures reconstructed image quality in decibels. |
| SSIM | Measures structural similarity between images. |
| Inference Time | Measures the time required to generate an enhanced image. |

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- OpenCV
- Matplotlib
- Scikit-image
- Google Colab
- Git and GitHub

## 📁 Project Structure

```text
SatelliteVision/
│
├── models/
│   ├── srcnn_best.keras
│   ├── esrgan_generator_final.keras
│   └── esrgan_generator_psnr_stage.keras
│
├── notebooks/
│   └── Model Training and Evaluation
│
├── results/
│
├── frontend/
│
├── requirements.txt
├── .gitattributes
└── README.md
```

*The folder structure may be updated as development progresses.*

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Shannon1805/SatelliteVision.git
```

### 2. Navigate to the Project Directory

```bash
cd SatelliteVision
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Dataset Setup

Download the EuroSAT dataset from kaggle and configure its directory in the project notebook or preprocessing script.

### 5. Run the Project

Open the relevant Jupyter Notebook in Google Colab or Jupyter Notebook to execute the model training and evaluation workflow.

## 📈 Expected Outcomes

- Improved visual quality of low-resolution satellite images.
- Better reconstruction of image details.
- Performance comparison of different deep learning architectures.
- Identification of a suitable super-resolution model for satellite imagery.

## 🌍 Applications

- Agriculture and crop monitoring.
- Urban planning and infrastructure development.
- Environmental monitoring.
- Disaster management.
- Land-use and land-cover analysis.

## 👩‍💻 Project Team

**Project Title:** SatelliteVision

**Team Members:**
- Shannon Francis Kounder
- Radhika Prashant Khapre
- Amruta Uttam Mane
- Prajakta Anil Kirdat

**Institution:** New Horizon Institute of Technology and Management (AICW)

**Project Guide:** Mr. Sandip Gupta

## 📌 Project Status

The project is under development.

- EuroSAT dataset preparation: Completed
- SRCNN implementation and training: Completed
- ESRGAN model development: In progress
- EDSR study and implementation: Planned
- Comparative performance analysis: In progress
- Frontend development: In progress

## 📜 License

This project is developed for academic and educational purposes.
