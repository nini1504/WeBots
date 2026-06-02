# pip install SpeechRecognition
# pip install pyaudio
# pip install openai

import speech_recognition as sr
from openai import OpenAI
import math

def captura_de_voz():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        print("Escutando...")
        audio = r.listen(source, timeout=10, phrase_time_limit=10)

    try:
        audio_falado = r.recognize_google(audio, language="pt-BR")
        print("Você disse: ", audio_falado)
    except sr.UnknownValueError:
        print("Não entendi o que vc disse.")
    except sr.RequestError:
        print("Falha ao conectar com o serviço de reconhecimento de voz.")

    return audio_falado


#Converter o audio recebido para embedding
def gerar_embedding(texto):
    myKey = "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"
    client = OpenAI(api_key=myKey)

    response = client.embeddings.create(
        input=texto,
        model="text-embedding-3-small",
        dimensions=256  # Define a dimensionalidade como 256
    )

    result_emb = response.data[0].embedding
    print("Embedding do texto", texto)
    print(result_emb[:10])
    return result_emb[:10]


#Precisa ser um dicionario, no formato comando-embedding
lista_comandos = ["Ande para frente", "Ande para o lado esquerdo", "Ande para o lado direito", "Ande para trás", "Gire 360 graus"]

# Usaremos a distância do cossseno, a mais utilizada para embeddings de texto
def calculo_similaridade(emb_entrada, emb_comando):
    #emb_entrada. Numerador: Produto Escalar (Dot Product)
    numerador = sum(a * b for a, b in zip(emb_entrada, emb_comando))
    
    # 2. Denominador: Produto das Magnitudes (Norma L2)
    mag_emb_entrada = math.sqrt(sum(i**2 for i in emb_entrada))
    mag_emb_comando = math.sqrt(sum(i**2 for i in emb_comando))
    denominador = mag_emb_entrada * mag_emb_comando
    return round(numerador/float(denominador),3)

def main():
   print("Iniciando execução do código")
   texto = captura_de_voz()
   valores = []
   i = 0

   if texto:
       emb_ent = gerar_embedding(texto)
       for c in lista_comandos:
           emb_comando = gerar_embedding(i)
       valores[i] = calculo_similaridade(emb_ent, emb_comando)
       i += 1
       print(valores)
       mais_similar = max(valores)
       print(mais_similar)

   else:
       print("Embedding nao pode ser gerado pq nao houve captura de voz")



if __name__ == "__main__":
    main()