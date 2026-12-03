import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import speech_recognition as sr
from pydub import AudioSegment
from pathlib import Path
import logging

BASE_DIR = Path(__file__).resolve().parent
INPUT_PATH = BASE_DIR / "chile.wav"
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
        if len(sound) <= 60000:
            return audio_path
    elif audio_path.name.endswith(".mp3"):
        sound = AudioSegment.from_mp3(audio_path)
        sound.export(f"{audio_path}.wav", format="wav")
        if len(sound) <= 60000:
            return f"{audio_path}.wav"

    if len(sound) > 60000:
        clip = sound[:60000].set_channels(1)
        wave_path = OUTPUT_DIR / f"60sec_{audio_path.stem}.wav"
        clip.export(wave_path, format="wav")
    return wave_path


def audio_analyzer(audio_full_path):
    with sr.AudioFile(str(audio_full_path)) as source:
        audio = recognizer.record(source)
    try:
        text = recognizer.recognize_google(audio)
        mood = analyzer.polarity_scores(text)["compound"]
        if mood >= 0.05:
            with open(OUTPUT_PATH, "w") as file:
                file.write(f"{audio_full_path.name} has generally a positive mood. 30 seconds of the lyrics are:{text}")
            logging.info(f"successfully written mood of {audio_full_path.name}")

        elif mood <= -0.05:
            with open(OUTPUT_PATH, "w") as file:
                file.write(f"{audio_full_path.name} has generally a Negative mood. 30 seconds of the lyrics are:\n{text}")
            logging.info(f"successfully written mood of {audio_full_path.name}")

        else:
            with open(OUTPUT_PATH, "w") as file:
                file.write(f"{audio_full_path.name} has generally a Neutral mood. 30 seconds of the lyrics are:\n{text}")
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




