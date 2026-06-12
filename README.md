# 🔢 CNN MNIST Digit Classifier

A full-stack **Convolutional Neural Network** app built with TensorFlow/Keras + Streamlit  
to classify handwritten digits (0–9) from the MNIST dataset.

---

## 📁 Project Structure

```
cnn_mnist/
├── app.py                    # Main Streamlit application (5 tabs)
├── requirements.txt          # Python dependencies
├── .streamlit/
│   └── config.toml           # Dark theme configuration
├── utils/
│   ├── __init__.py
│   ├── model_utils.py        # CNN build / train / evaluate / save / predict
│   └── plot_utils.py         # All visualisations (Plotly + Matplotlib)
└── models/                   # Auto-created after first training
    ├── cnn_model.keras        # Saved CNN weights
    └── history.pkl            # Training history
```

---

## ⚡ Local Setup & Execution

### 1. Prerequisites
- Python 3.9 – 3.11 (recommended: 3.10)
- pip

### 2. Enter project folder
```bash
cd cnn_mnist
```

### 3. Create virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. Run the app
```bash
streamlit run app.py
```

Opens at **http://localhost:8501**

---

## 🚀 Deploy to Streamlit Cloud

1. Push this folder to a **GitHub repository**
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → connect your GitHub repo
4. Set:
   - **Repository**: your repo
   - **Branch**: `main`
   - **Main file path**: `app.py`
5. Click **Deploy** 🎉

> The `models/` folder is ephemeral on Streamlit Cloud — users need to retrain each session.
> For persistent models, integrate with Hugging Face Hub or Google Drive.

---

## 🧠 App Features (5 Tabs)

| Tab | Description |
|-----|-------------|
| 📊 **Dataset** | Sample grid, class distribution, pixel statistics |
| 🏋️ **Train & Evaluate** | Live training progress, confusion matrix, per-class metrics, misclassified examples |
| 🔮 **Predict** | Upload single image, batch upload, random test-set samples |
| 🔬 **Insights** | Conv filter visualisation, feature maps, confidence histograms, per-class accuracy |
| 🏗️ **Architecture** | Visual block diagram, parameter table, Keras model summary |

---

## 🛠️ Configurable Hyperparameters (Sidebar)

| Parameter | Range | Default |
|-----------|-------|---------|
| Conv Blocks | 1–4 | 2 |
| Base Filters | 16/32/64/128 | 32 |
| Kernel Size | 3/5/7 | 3 |
| Dense Units | 64/128/256/512 | 128 |
| Batch Normalisation | On/Off | On |
| Conv Dropout | 0–0.5 | 0.25 |
| Dense Dropout | 0–0.6 | 0.5 |
| L2 Regularisation | None/1e-4/1e-3/1e-2 | None |
| Learning Rate | 1e-4 to 5e-3 | 1e-3 |
| Max Epochs | 5–50 | 20 |
| Batch Size | 32/64/128/256 | 128 |
| Validation Split | 5%–20% | 10% |

---

## 📦 Key Dependencies

| Package | Purpose |
|---------|---------|
| `streamlit` | Web UI |
| `tensorflow` / `keras` | CNN model |
| `scikit-learn` | Metrics (confusion matrix, classification report) |
| `Pillow` | Image loading |
| `opencv-python-headless` | Image preprocessing (resize, invert) |
| `plotly` | Interactive charts |
| `matplotlib` | Image grids & filter visualisation |
| `numpy` / `pandas` | Numerics & data |

---

## 🎯 Expected Performance

With default settings (~20 epochs):
- **Test Accuracy**: ~99%
- **Training time**: ~2–5 min (CPU), ~30s (GPU)
