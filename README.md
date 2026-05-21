# Real-Time Speech Translator

A powerful, entirely local, and real-time speech-to-text and translation application. This tool listens to your microphone, transcribes spoken English on the fly using the Moshi/Mimi models, and instantly translates the transcribed sentences into Turkish using `quickmt`. 

Everything runs locally on your machine, leveraging GPU acceleration for minimal latency, and is displayed in the terminal with a clean, color-coded UI.

## 🚀 Features

* **Real-Time Audio Processing:** Captures continuous audio streams from your microphone using `sounddevice` and processes them in dynamic chunks.
* **Local Speech-to-Text (STT):** Utilizes the `stt-2.6b-en` Moshi/Mimi model for highly accurate, offline English transcription.
* **Instant Translation:** Seamlessly integrates `quickmt` to translate the transcribed English text into Turkish in real-time.
* **GPU Accelerated:** Fully optimized for CUDA (`cu121`) to ensure low-latency inference for both STT and translation tasks.
* **Clean Terminal UI:** Uses ANSI escape sequences to provide a distraction-free, color-coded interface (Red for English transcription, Blue for Turkish translation).

## 🛠️ Architecture

1. **Audio Ingestion:** Captures 100ms audio chunks from the selected input device.
2. **Tensor Processing:** Converts the NumPy audio arrays into PyTorch tensors, resamples them if necessary, and continuously feeds them into a processing buffer.
3. **Moshi/Mimi Inference:** Once the buffer reaches the required frame size (1920 samples for 12.5 Hz frame rate), the STT model generates sentence pieces.
4. **Translation & Rendering:** Complete sentences are detected via punctuation, passed to the `quickmt` translator (`translator_helper.py`), and then rendered beautifully in the terminal.

## 📋 Prerequisites

* **Python:** `>= 3.12`
* **Hardware:** A CUDA-compatible NVIDIA GPU is highly recommended for real-time performance.
* **Package Manager:** [uv](https://github.com/astral-sh/uv) (Fast Python package installer)
* **Microphone:** A working audio input device.

## ⚙️ Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd speachTranslator

```

2. **Prepare Local Models & Assets:**
Before running the application, ensure you have the required local models placed in the project root:
* `stt-2.6b-en/`: Directory containing the Moshi/Mimi weights and tokenizer (`model.safetensors`, `config.json`, etc.).
* `quickmt-en-tr/`: Directory containing the `quickmt` translation model.
* `en_core_web_trf-3.7.3-py3-none-any.whl`: The local Spacy transformer wheel (as referenced in `pyproject.toml`).
* `quickmt/`: The local QuickMT source directory.


3. **Install Dependencies:**
This project uses `uv` for dependency management and enforces the `pytorch-cu121` index for CUDA 12.1 support. Run the following command to sync and install everything:
```bash
uv sync

```



## 🎙️ Usage

1. **Start the Application:**
Run the main script to start the STT and translation engine:
```bash
python main.py

```


2. **Select Audio Device:**
Upon starting, the terminal will display a list of available audio devices. Find your microphone in the list and type its corresponding **ID**, then press `Enter`.
3. **Speak:**
Start speaking in English. The application will clear the screen and begin printing your transcribed speech and its Turkish translation in real-time!
*Press `Ctrl+C` to safely exit the application.*

