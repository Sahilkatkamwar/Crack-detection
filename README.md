# 🧠 AI-Based Crack Detection System

An **AI-powered crack detection system** built using **OpenCV and Deep Learning** to automatically identify, analyze, and measure surface cracks from images.
This project focuses on **structural fault detection**, providing insights like crack length, coverage, and affected area.

---

## 🚀 Features

* 🔍 Crack detection using image processing & ML techniques
* 📏 Measurement of crack length and coverage
* 🧪 Image preprocessing & augmentation pipeline
* ⚡ Efficient training and inference pipeline
* 📊 Visual output with highlighted cracks
* 🧩 Modular and extensible codebase

---

## 🖼️ Demo

### 🔹 Input Image

![Input Image](assests/input.png)

### 🔹 Detected Crack Output

![Output Image](assests/output.png)

> Example Output:
>
> * **Total Crack Length:** 7.3 cm
> * **Coverage:** 5.00%
> * **Total Area:** 677.8 cm²

---

## 🏗️ Project Structure

```
training-program/
├── script/
│   ├── train.py            # Model training pipeline
│   ├── detect.py           # Crack detection inference
│   ├── patch_image.py      # Image preprocessing & patching
│   ├── requirements.txt    # Dependencies
│   └── .venv/              # Virtual environment (ignored)
├── images/                 # Raw input images
├── images_resized/         # Preprocessed images
├── masks/                  # Ground truth masks
├── results/                # Output results
├── logs/                   # Training logs
├── models/                 # Saved models
├── tests/                  # Test cases
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the repository

```
git clone https://github.com/your-username/crack-detection.git
cd crack-detection/script
```

### 2. Create virtual environment

```
python -m venv .venv
```

### 3. Activate environment

**Windows:**

```
.venv\Scripts\activate
```

**Linux / Mac / Git Bash:**

```
source .venv/bin/activate
```

### 4. Install dependencies

```
pip install -r requirements.txt
```

---

## ▶️ Usage

### 🔹 Train the model

```
python train.py
```

### 🔹 Run crack detection

```
python detect.py
```

---

## 🧠 How It Works

1. **Preprocessing**

   * Image resizing and normalization
   * Noise reduction and enhancement

2. **Data Augmentation**

   * Performed using `albumentations`
   * Improves model robustness

3. **Model Training**

   * Deep learning-based segmentation approach
   * Learns crack patterns from labeled data

4. **Inference**

   * Detects cracks in new images
   * Outputs highlighted cracks + metrics

---

## 📊 Output Metrics

* Crack Length (cm)
* Crack Coverage (%)
* Total Affected Area (cm²)

---

## ⚠️ Known Issues

* TensorFlow 2.12 requires **Python 3.8–3.10**
* May face compatibility issues on Python 3.11+
* Performance depends on image quality and lighting conditions

---

## 🔮 Future Improvements

* Real-time crack detection (video input)
* Deployment as a web app
* Integration with IoT sensors for predictive maintenance
* Model optimization for edge devices

---

## 🤝 Contributing

Contributions are welcome! Feel free to:

* Fork the repo
* Create a new branch
* Submit a pull request

---

## 📜 License

This project is open-source and available under the MIT License.

---

## ⭐ Show Your Support

If you found this project useful, consider giving it a ⭐ on GitHub!
