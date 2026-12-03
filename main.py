import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import speech_recognition as sr
from pydub import AudioSegment
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INPUT_PATH = BASE_DIR / "spotifydown.com - Hark Now Hear.mp3"
OUTPUT_DIR = BASE_DIR / "Analyzed Output"
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
OUTPUT_PATH = OUTPUT_DIR / "utput.txt"

nltk.download("vader_lexicon")

recognizer = sr.Recognizer()
analyzer = SentimentIntensityAnalyzer()

def audio_formater(audio_path):
    if audio_path.name.endswith(".wav"):
        return audio_path.name
    elif audio_path.name.endswith(".mp3"):
        mp3_sound = AudioSegment.from_mp3(audio_path)
        mp3_sound.export(f"{audio_path.name}.wav", format="wav")
        return f"{audio_path.name}.wav"




def audio_analyzer(audio_full_path):
    with sr.AudioFile(audio_full_path) as source:
        audio = recognizer.record(source)
    try:
        text = recognizer.recognize_google(audio)
        if analyzer.polarity_scores(text)["compound"] > 0:
            print("positive mood")
        else:
            print("Negative mood")

    except sr.UnknownValueError:
        print("This audio file does not contain any recognizable speech.")
    except sr.RequestError as e:
        print("Could not reach the speech recognition service: {e}")

def main():
    audio = audio_formater(INPUT_PATH)
    audio_analyzer(audio)

if __name__ == "__main__":
    main()




