# Fish Image Classification using Deep CNN & Transfer Learning

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0%2B-orange.svg)](https://www.tensorflow.org/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-info.svg)](https://www.kaggle.com/code/basaktamer/fish-image-classification-cnn-transfer-model)

## 📌 Project Overview
Monitoring marine biodiversity is essential for sustainable fishing and environmental protection. This project develops a **Deep Learning** model to automate the identification of various fish species. By comparing a custom-built Convolutional Neural Network (CNN) with established **Transfer Learning** architectures, the project identifies the most efficient way to process complex biological textures and shapes.

## 📊 Dataset Information
- **Source:** [A Large-Scale Fish Dataset - Kaggle](https://www.kaggle.com/datasets/crowww/a-large-scale-fish-dataset)
- **Scale:** 9,000 images in total.
- **Classes:** 9 distinct species, including:
  - Gilt Head Bream, Red Sea Bream, Sea Bass, Red Mullet, Horse Mackerel, Black Sea Sprat, Striped Red Mullet, Trout, and Shrimp.

## 🛠️ Technical Workflow
1. **Data Preparation:** - Utilized `flow_from_directory` for efficient memory management of 9,000 images.
   - Performed normalization and pixel-scaling to prepare raw imagery for neural network input.
2. **Architecture Design:**
   - **Custom CNN:** A 5-layer sequential model designed to learn specific fin and scale patterns from scratch.
   - **Transfer Learning (MobileNet/VGG16):** Leveraged pre-trained weights to achieve rapid convergence and high accuracy, proving the effectiveness of feature extraction from large-scale general datasets.
3. **Regularization & Optimization:** - Applied **Dropout** and **MaxPooling** to reduce spatial dimensions and prevent overfitting.
   - Used the **Adam Optimizer** for efficient learning rate management.

## 🚀 Key Insights
- **Model Comparison:** Transfer Learning models reached target accuracy levels significantly faster than the custom CNN, making them ideal for real-time monitoring applications.
- **Commercial Viability:** Such models can be deployed in the fishing industry for automated catch sorting and sustainable population tracking.

## 📂 Repository Structure
- `Fish_Image_Classification.ipynb`: Full Jupyter Notebook containing the training pipeline.
- `README.md`: Project documentation and overview.

---
**Author:** Basak Tamer  
**Part of:** 41-Project Data Science Portfolio