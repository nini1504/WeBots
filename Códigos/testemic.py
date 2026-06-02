# pip install SpeechRecognition
# pip install pyaudio
# pip install openai

import speech_recognition as sr

r = sr.Recognizer()
with sr.Microphone() as source:
    r.adjust_for_ambient_noise(source, duration=1)
    print("Escutando...")
    audio = r.listen(source)

try:
    audio_falado = r.recognize_google(audio, language="pt-BR")
    print("Você disse: ", audio_falado)
    
except sr.UnknownValueError:
    print("Não entendi o que vc disse.")
except sr.RequestError:
    print("Falha ao conectar com o serviço de reconhecimento de voz.")

    # return audio_falado
