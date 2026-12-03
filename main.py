import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import speech_recognition as sr
from pydub import AudioSegment
from pathlib import Path
import logging

BASE_DIR = Path(__file__).resolve().parent
INPUT_PATH = BASE_DIR / "spotifydown.com - Hark Now Hear.mp3"
OUTPUT_DIR = BASE_DIR / "Analyzed Output"
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
OUTPUT_PATH = OUTPUT_DIR / "output.txt"

nltk.download("vader_lexicon")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

recognizer = sr.Recognizer()
analyzer = SentimentIntensityAnalyzer()

def audio_formater(audio_path):
    if audio_path.name.endswith(".wav"):
        sound = AudioSegment.from_wav(audio_path)
    elif audio_path.name.endswith(".mp3"):
        sound = AudioSegment.from_mp3(audio_path)

    clip = sound[30000:60000]
    wave_path = OUTPUT_DIR / f"30sec_{audio_path.stem}.wav"
    clip.export(wave_path, format="wav")
    print(wave_path)
    return wave_path


def audio_analyzer(audio_full_path):
    with sr.AudioFile(audio_full_path) as source:
        audio = recognizer.record(source)
    try:
        text = recognizer.recognize_google(audio)
        if analyzer.polarity_scores(text)["compound"] > 0:
            with open(OUTPUT_PATH, "w") as file:
                file.write(f"{audio_full_path.name} has generally a positive mood")
            logging.info(f"successfully written mood of {audio_full_path.name}")
        else:
            with open(OUTPUT_PATH, "w") as file:
                file.write(f"{audio_full_path.name} has generally a Negative mood")
            logging.info(f"successfully written mood of {audio_full_path.name}")

    except sr.UnknownValueError:
        logging.error("This audio file does not contain any recognizable speech.")
    except sr.RequestError as e:
        logging.error(f"Could not reach the speech recognition service: {e}")

def main():
    audio = audio_formater(INPUT_PATH)
    audio_analyzer(audio)

if __name__ == "__main__":
    main()




