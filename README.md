# Multimodal Deepfake Detection System

[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A master's research project for detecting synthetic media (deepfakes) in **images and audio** using state-of-the-art AI models: **EfficientNetV2** and **Wav2Vec2**. Developed by Josephine Undie as part of her Master's program at the University of Jos, Nigeria.

## Live Demo

![Demo](resources/images/Live_demo.gif)

## Key Features

- **Advanced Media Analysis**: Detect manipulated content across multiple formats (images, audio)
- **High-Performance AI Models**: 
  - **EfficientNetV2** for image forgery detection
  - **Wav2Vec2** for detecting voice synthesis artifacts in audio
- **User-Friendly Interface**: Modern drag-and-drop media upload with instant deepfake detection
- **Real-time Processing**: Get results in under 2 seconds

## Supported Formats

- **Images**: JPG, PNG
- **Audio**: MP3, WAV

## System Architecture

![architecture diagram](resources/images/system_architecture.png)

---

## 📋 Table of Contents

- [System Requirements](#system-requirements)
- [Installation Guide](#installation-guide)
  - [Linux/macOS](#linuxmacos-installation)
  - [Windows](#windows-installation)
- [Running the Application](#running-the-application)
- [Testing](#testing)
- [Project Structure](#project-structure)
- [Model Retraining](#model-retraining)
- [Troubleshooting](#troubleshooting)

---

## System Requirements

### Minimum Requirements
- **Python**: 3.10 or higher
- **RAM**: 4GB (8GB recommended for model training)
- **Storage**: 2GB free space
- **Git LFS**: Required for downloading model files

### Supported Operating Systems
- Linux (Ubuntu 20.04+, Debian, Fedora, etc.)
- macOS 10.15+
- Windows 10/11

---

## Installation Guide

### Linux/macOS Installation

#### Step 1: Install Git LFS

**Ubuntu/Debian:**
```bash
sudo apt-get update
sudo apt-get install git-lfs
git lfs install
```

**Fedora:**
```bash
sudo dnf install git-lfs
git lfs install
```

**macOS (using Homebrew):**
```bash
brew install git-lfs
git lfs install
```

#### Step 2: Clone the Repository

```bash
git clone https://github.com/Akshayredekar07/Multimodal-Deepfake-Detection.git
cd Multimodal-Deepfake-Detection
```

#### Step 3: Download Model Files via Git LFS

> **IMPORTANT**: The AI models are stored using Git LFS and must be downloaded separately.

```bash
git lfs pull
```

This will download the actual model files:
- `backend/models/image_model/EfficientnetV2_model.pth` (~474 MB)
- `backend/models/audio_model/` (Wav2Vec2 model files)

**Verify the download:**
```bash
# Check image model size (should be ~474 MB, not 134 bytes)
ls -lh backend/models/image_model/EfficientnetV2_model.pth
```

#### Step 4: Navigate to Backend Directory

```bash
cd backend
```

#### Step 5: Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

#### Step 6: Install Dependencies

**Option 1: Using pip (Recommended)**
```bash
pip install -r requirements.txt
```

**Option 2: Using uv (faster)**
```bash
pip install uv
uv sync
```

#### Step 7: Run the Application

```bash
uvicorn app.main:app --reload
```

or 

```bash
python -m uvicorn app.main:app --reload
```

The application will start on: **http://localhost:8000**

---

### Windows Installation

#### Step 1: Install Git LFS

**Download and Install:**
1. Download Git LFS from: https://git-lfs.github.com/
2. Run the installer (`git-lfs-windows-*.exe`)
3. Open **Command Prompt** or **PowerShell** and run:
   ```cmd
   git lfs install
   ```

#### Step 2: Clone the Repository

```cmd
git clone https://github.com/Akshayredekar07/Multimodal-Deepfake-Detection.git
cd Multimodal-Deepfake-Detection
```

#### Step 3: Download Model Files via Git LFS

> **IMPORTANT**: The AI models are stored using Git LFS and must be downloaded separately.

```cmd
git lfs pull
```

This will download the actual model files:
- `backend\models\image_model\EfficientnetV2_model.pth` (~474 MB)
- `backend\models\audio_model\` (Wav2Vec2 model files)

**Verify the download:**
```cmd
dir backend\models\image_model\EfficientnetV2_model.pth
```

The file size should be approximately 474 MB, not 134 bytes.

#### Step 4: Navigate to Backend Directory

```cmd
cd backend
```

#### Step 5: Create Virtual Environment

```cmd
python -m venv venv
venv\Scripts\activate
```

#### Step 6: Install Dependencies

```cmd
pip install -r requirements.txt
```

> **Note**: If you encounter `audioop` errors with Python 3.13+, the `audioop-lts` package has been added to requirements.txt to handle this.

#### Step 7: Run the Application

```cmd
uvicorn app.main:app --reload
```

The application will start on: **http://localhost:8000**

---

## Running the Application

Once the server is running, open your web browser and navigate to:

```
http://localhost:8000
```

### Using the Application

1. **Homepage**: View system information and capabilities
2. **Upload Media**: 
   - Drag and drop or click to select files
   - Supported: JPG, PNG, MP3, WAV
   - Maximum file size: 20MB
3. **View Results**:
   - Classification: Real or Fake
   - Confidence Score (percentage)
   - Processing time

### Stopping the Server

Press `Ctrl + C` in the terminal to stop the server.

---

## Testing

The project includes sample test files to verify the detection system:

### Test Fake Samples
```bash
backend/test/deepfakes/
├── *.jpg          # Fake images
├── *.png          # AI-generated images
└── *.wav          # Synthetic audio files
```

### Test Real Samples
```bash
backend/test/real/
├── *.jpg          # Authentic images
└── *.wav          # Real audio files
```

### Running Tests

1. Navigate to **http://localhost:8000**
2. Upload a file from `backend/test/deepfakes/` (should detect as **Fake**)
3. Upload a file from `backend/test/real/` (should detect as **Real**)

---

## Project Structure

```
Multimodal-Deepfake-Detection/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── audio_detection.py     # Wav2Vec2-based audio detection
│   │   ├── config.py              # Configuration and paths
│   │   ├── image_detection.py     # EfficientNetV2-based image detection
│   │   └── main.py                # FastAPI backend entry point
│   │
│   ├── models/
│   │   ├── audio_model/           # Wav2Vec2 model files (Git LFS)
│   │   └── image_model/
│   │       └── EfficientnetV2_model.pth  # Image model (Git LFS)
│   │
│   ├── templates/
│   │   ├── index.html             # Main web interface
│   │   └── static/
│   │       ├── css/styles.css     # Modern UI styles
│   │       └── js/script.js       # Frontend logic
│   │
│   ├── test/
│   │   ├── deepfakes/             # Fake sample files
│   │   └── real/                  # Real sample files
│   │
│   ├── notebook/
│   │   ├── audio_detection/       # Audio model training notebooks
│   │   └── image_detection/       # Image model training notebooks
│   │
│   ├── config.yaml                # Model paths configuration
│   ├── requirements.txt           # Python dependencies
│   └── pyproject.toml             # Project metadata
│
└── README.md                      # This file
```

---

## Model Retraining

### Image Model (EfficientNetV2)

**Training Notebooks**: `backend/notebook/image_detection/`

**Dataset Structure:**
```
dataset/
├── train/
│   ├── fake/      # Deepfake images
│   └── real/      # Authentic images
└── val/
    ├── fake/
    └── real/
```

**Recommended Datasets:**
- FaceForensics++
- Deepfake Detection Challenge (DFDC)
- Celeb-DF

**Training Process:**
1. Prepare your dataset in the above structure
2. Open `backend/notebook/image_detection/model_training.py`
3. Adjust hyperparameters (learning rate, batch size, epochs)
4. Run training
5. Save weights to `backend/models/image_model/EfficientnetV2_model.pth`

---

### Audio Model (Wav2Vec2)

**Training Notebook**: `backend/notebook/audio_detection/model_train_5.0.ipynb`

**Dataset Structure:**
```
audio_dataset/
├── train/
│   ├── fake/      # Deepfake audio (.wav, .mp3)
│   └── real/      # Authentic audio
└── val/
    ├── fake/
    └── real/
```

**Recommended Datasets:**
- ASVspoof 2019/2021
- FakeAVCeleb
- DFDC audio tracks

**Training Process:**
1. Prepare audio files (convert all to WAV format if needed)
2. Open the Jupyter notebook
3. Follow the training steps
4. Save model to `backend/models/audio_model/`

---

## Troubleshooting

### Issue: "No module named 'audioop'"

**Problem**: Python 3.13+ removed the built-in `audioop` module.

**Solution**: The `audioop-lts` package is included in `requirements.txt`. If you still see this error:
```bash
pip install audioop-lts
```

---

### Issue: Model file is only 134 bytes

**Problem**: Git LFS models weren't downloaded.

**Solution**:
```bash
# Make sure Git LFS is installed
git lfs install

# Pull the model files
git lfs pull

# Verify model size
ls -lh backend/models/image_model/EfficientnetV2_model.pth
```

The file should be ~474 MB, not 134 bytes.

---

### Issue: "Invalid file type" error for MP3 files

**Problem**: Browser MIME type compatibility.

**Solution**: The frontend now supports both `audio/mp3` and `audio/mpeg` MIME types. Clear your browser cache and try again.

---

### Issue: All images show as "Authentic"

**Possible Causes:**
1. Model files not properly downloaded (check Git LFS)
2. Model needs retraining on more diverse datasets

**Solution**:
1. Verify model file size (should be ~474 MB)
2. Test with known deepfakes from `backend/test/deepfakes/`
3. Consider retraining the model with additional data

---

## Development

### Backend (FastAPI)
- **Entry Point**: `backend/app/main.py`
- **Image Detection**: `backend/app/image_detection.py`
- **Audio Detection**: `backend/app/audio_detection.py`
- **Configuration**: `backend/config.yaml`

### Frontend
- **HTML**: `backend/templates/index.html`
- **CSS**: `backend/templates/static/css/styles.css`
- **JavaScript**: `backend/templates/static/js/script.js`

---

##  Docker Setup (Optional)

### Build Docker Image

```bash
docker build -t mdfd-app .
```

### Run Container

```bash
docker compose up -d
```

### Access Application

Visit: http://localhost:8000

---

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Commit your changes: `git commit -m "Add feature"`
4. Push to branch: `git push origin feature-name`
5. Submit a Pull Request

---

## License

This project is licensed under the [MIT License](LICENSE).

---

## About

**Author**: Josephine Undie  
**Institution**: University of Jos, Nigeria  
**Program**: Master's in Computer Science  
**Focus**: Deep Learning for Synthetic Media Detection

For questions or collaboration:
- Create an issue on GitHub
- Email: akshayredekar04@gmail.com

---

## Acknowledgments

- EfficientNetV2 model architecture
- Wav2Vec2 from Hugging Face Transformers
- FastAPI web framework
- University of Jos

---

© 2026 Josephine Undie | Master's Research Project | University of Jos, Nigeria
