import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import speech_recognition as sr
from pydub import AudioSegment

nltk.download("vader_lexicon")

recognizer = sr.Recognizer()
analyzer = SentimentIntensityAnalyzer()

def audio_formater(audio_path):
    if audio_path.name.endswith(".wav"):
        return audio_path.name
    elif audio_path.name.endswith(".mp3"):



def audio_analyzer():
    with sr.AudioFile("chile.wav") as source:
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



