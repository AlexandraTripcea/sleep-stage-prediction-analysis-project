# 😴 Sleep Stage Predictor

AI-powered sleep stage classification (Wake, NREM, REM) using deep learning.

**Features:** LSTM/BiLSTM/Transformer models • Config-based training • Streamlit UI • Docker support

---

## 📁 Project Structure

```
sleep-stage-predictor/
├── config/                    # YAML configs (lstm_config.yaml, bi_lstm_config.yaml, etc.)
├── src/
│   ├── models/               # LSTM, BiLSTM, Transformer implementations
│   ├── data/                 # Data loader & trainer
│   ├── utils/                # Config loader
│   └── inference/            # Predictor for inference
├── data/                     # Dataset (download separately)
│   ├── labels/
│   ├── motion/
│   ├── heart_rate/
│   └── steps/
├── models/                   # Trained models (.pt files)
├── cache/                    # Cached preprocessed data
├── app.py                    # Streamlit interface
├── train.py                  # Training script
└── requirements.txt
```

---

## 🚀 Quick Start

### Local Setup

```bash
# 1. Setup environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Download dataset
# URL: https://physionet.org/content/sleep-accel/1.0.0/
# Extract to data/ folder (labels/, motion/, heart_rate/, steps/)

# 3. Train model
python train.py --config config/lstm_config.yaml

# 4. Run Streamlit
streamlit run app.py
# Open: http://localhost:8501
```

### Docker Setup

```bash
# Build and run
docker-compose up

# Open: http://localhost:8501
```


## 🧠 Available Models

| Model | Config | Description |
|-------|--------|-------------|
| **LSTM** | `lstm_config.yaml` | Classic recurrent network, fast training |
| **BiLSTM** | `bi_lstm_config.yaml` | Bidirectional context, better accuracy |
| **Transformer** | `training_config.yaml` | Self-attention, highest accuracy |

**Train any model:**
```bash
python train.py --config config/lstm_config.yaml
python train.py --config config/bi_lstm_config.yaml
python train.py --config config/training_config.yaml
```

---

## ⚙️ Configuration

Edit `config/training_config.yaml` (this is the main config that will be used):

```yaml
model:
  architecture: "lstm"  # lstm, bidirectional_lstm, transformer

training:
  lookback_window: 512  # Sequence length (seconds)
  epochs: 50
  batch_size: 64
  learning_rate: 0.0001

architectures:
  lstm:
    layers: [128, 64, 32]  # LSTM hidden units
    dropout: 0.3

loss:
  type: "focal"          # focal or cross_entropy
  focal_gamma: 2.0
```

---

## 🎮 Streamlit Interface

Two modes:
1. **Single Prediction** - Predict stage from heart rate/motion inputs
2. **Night Simulation** - Generate full-night hypnogram

---

## 🔧 Training Options

```bash
# Standard training (uses cache)
python train.py --config config/lstm_config.yaml

# Clear cache and retrain
python train.py --config config/lstm_config.yaml --clear-cache

# Disable cache
python train.py --config config/lstm_config.yaml --no-cache
```

---

## 🐛 Troubleshooting

| Problem | Solution |
|---------|----------|
| Config not found | Check file exists in `config/` |
| No module 'src' | Run from project root |
| Model not found | Train model first |
| Out of memory | Reduce `batch_size` to 32 or 16 |
| Port in use | `streamlit run app.py --server.port 8502` |

**Clear cache:**
```bash
rm -rf cache/
```
---

## 🔍 Features Used

4 engineered features per timestep:
- Motion magnitude (gravity-adjusted)
- HR std 30s
- HR std 60s  
- HR std 120s

Input shape: `(batch_size, 512, 4)`

---

## 📦 Note
app.py could be improved, it's not in the best state, but it serves as a good demo for the application

## 📦 Dependencies

- PyTorch 2.1.0
- NumPy, Pandas, scikit-learn
- Streamlit 1.28.0
- Plotly 5.17.0

---

**Dataset:** [PhysioNet Sleep-Accel](https://physionet.org/content/sleep-accel/1.0.0/)