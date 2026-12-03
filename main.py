import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import speech_recognition as sr

nltk.download("vader lexicon")

recognizer = sr.Recognizer()

with sr.AudioFile("chile.wav") as source:
    audio = recognizer.record(source)

text = recognizer.recognize_google(audio)
print(f"song: {text}")


