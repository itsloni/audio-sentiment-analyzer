# Audio Sentiment Analyzer

A Python NLP and audio-processing utility that normalizes `.wav` and `.mp3` audio files, transcribes spoken content using Google Speech Recognition, detects non-speech audio gracefully, and evaluates emotional tone using NLTK VADER sentiment analysis.

## Key Features
* **Automated Audio Normalization (`pydub`):** Supports both `.wav` and `.mp3` inputs, automatically converting `.mp3` files to `.wav` and trimming recordings longer than 60 seconds into mono clips optimized for speech recognition.
* **Speech-to-Text Transcription (`SpeechRecognition`):** Transcribes spoken audio into text while cleanly catching non-speech/silent files (`UnknownValueError`) and API connectivity issues (`RequestError`).
* **VADER Sentiment Scoring (`NLTK`):** Evaluates compound polarity scores (`>= 0.05` Positive, `<= -0.05` Negative, otherwise Neutral) and exports a structured summary report.
* **Production Architecture:** Uses `pathlib` anchored to `__file__`, structured `logging`, and modular separation between audio formatting and sentiment analysis.

## Project Structure
```text
audio-sentiment-analyzer/
├── main.py             # Audio formatter, transcription, and sentiment pipeline
├── requirements.txt    # Python dependencies (nltk, SpeechRecognition, pydub)
├── .gitignore          # Ignored audio outputs, logs, and virtual environment files
└── README.md           # Project documentation
```

## Setup & Usage

1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com/itsloni/audio-sentiment-analyzer
   cd audio-sentiment-analyzer
   pip install -r requirements.txt
   ```
   *(Note: Ensure `ffmpeg` is installed on your system if processing `.mp3` files with `pydub`.)*

2. **Place your target audio file** (`chile.wav` or `.mp3`) in the root directory.

3. **Run the analyzer:**
   ```bash
   python main.py
   ```
   The transcribed text and mood classification will be saved to `Analyzed Output/output.txt`.
