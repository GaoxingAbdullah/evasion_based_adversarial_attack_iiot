# Evasion-Based Adversarial Attacks on Machine Learning Models for Network Intrusion Detection in IIoT Systems

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the implementation code for the research paper "Evasion-Based Adversarial Attacks on Machine Learning Models for Network Intrusion Detection in IIoT Systems."


## 🔍 Overview

This research investigates the vulnerability of machine learning-based Network Intrusion Detection Systems (NIDS) in Industrial Internet of Things (IIoT) environments to adversarial attacks. We implement and evaluate four state-of-the-art evasion attacks against four popular ML classifiers using the NSL-KDD dataset.

### Key Contributions

- Comprehensive evaluation of ML-based NIDS robustness in IIoT contexts
- Implementation of both white-box (FGSM, PGD) and black-box (Boundary, HopSkipJump) attacks
- Feature-importance guided adversarial perturbations using LIME

## ✨ Features

- **Multiple ML Models**: Logistic Regression, K-Nearest Neighbors, Random Forest, Multi-Layer Perceptron
- **Adversarial Attacks**:
  - Fast Gradient Sign Method (FGSM)
  - Projected Gradient Descent (PGD)
  - Boundary Attack
  - HopSkipJump Attack
- **Interpretability**: LIME-based saliency maps for feature importance
- **Comprehensive Metrics**: Accuracy, Precision, Recall, F1-Score, ROC-AUC

## 📦 Requirements

### Python Version
- Python 3.8 or higher

### Dependencies

```
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0
seaborn>=0.11.0
scikit-learn>=1.0.0
tensorflow>=2.8.0
lime>=0.2.0.1
```

## 🚀 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/GaoxingAbdullah/evasion_based_adversarial_attack_iiot.git
cd evasion_based_adversarial_attack_iiot
```

### 2. Create Virtual Environment (Recommended)

```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using conda
conda create -n iiot-adversarial python=3.8
conda activate iiot-adversarial
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## 📊 Dataset

This project uses the **NSL-KDD dataset**, an improved version of the KDD Cup 1999 dataset commonly used for network intrusion detection research.

### Download NSL-KDD Dataset

1. **Official Source**: Download from [NSL-KDD Dataset](https://www.unb.ca/cic/datasets/nsl.html)

2. **Direct Download**:
```bash
mkdir -p nsl-kdd
cd nsl-kdd
wget https://www.unb.ca/cic/datasets/nsl.html
# Extract KDDTrain+.txt and KDDTest+.txt
```

3. **Manual Setup**:
   - Create a folder named `nsl-kdd` in the project root
   - Place `KDDTrain+.txt` in the `nsl-kdd/` folder

### Dataset Structure

```
project-root/
├── nsl-kdd/
│   ├── KDDTrain+.txt      # Training data (required)
│   └── KDDTest+.txt       # Test data (optional)
```

## 💻 Usage

### Basic Usage

```bash
python adversarial_attacks_iiot.py
```

### Expected Output

The script will:
1. Load and preprocess the NSL-KDD dataset
2. Train four ML models
3. Evaluate models on clean data
4. Generate LIME-based saliency maps
5. Execute four adversarial attacks
6. Display comprehensive results table
7. Generate three plots:
   - `results_comparison.png` - Metrics across all scenarios
   - `attack_effectiveness.png` - Attack success rates
   - `roc_curves.png` - ROC curves for clean data


## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👥 Authors

- **[Abdulai Yakubu]** - *Primary Researcher* 

## 🙏 Acknowledgments

- NSL-KDD Dataset: University of New Brunswick
- LIME Library: Marco Tulio Ribeiro et al.
- TensorFlow Team for adversarial robustness tools
- Scikit-learn community
