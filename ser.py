from transformers import AutoModelForSequenceClassification, AutoTokenizer
import speech_recognition as sr
import torch
import torch.nn.functional as F

model_name = "j-hartmann/emotion-english-distilroberta-base"
model = AutoModelForSequenceClassification.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

emotion_labels = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

recognizer = sr.Recognizer()

with sr.Microphone() as source:
    print('Clearing background noise...')
    recognizer.adjust_for_ambient_noise(source, duration=1)
    print('Waiting for your message...')
    recordedaudio = recognizer.listen(source)
    print('Done recording...')

try:
    print('Recognizing speech...')
    text = recognizer.recognize_google(recordedaudio, language='en-US')
    print('Your message:', text)

    inputs = tokenizer(text, return_tensors="pt", padding="max_length",
                       truncation=True, max_length=128)
    
    with torch.no_grad():
        logits = model(**inputs).logits
    
    probabilities = F.softmax(logits, dim=-1).numpy()[0]

    print("\n--- Emotion Probabilities ---")
    results = sorted(zip(emotion_labels, probabilities), key=lambda x: x[1], reverse=True)
    for emotion, prob in results:
        bar = "█" * int(prob * 20)
        print(f"{emotion:<10} {bar:<20} {prob:.4f}")

    print(f"\nDetected Emotion: {results[0][0].upper()}")

except sr.UnknownValueError:
    print("Speech samajh nahi aaya, dobara boliye.")
except sr.RequestError as e:
    print(f"Google Speech service error: {e}")
except Exception as ex:
    print(f"Error: {ex}")