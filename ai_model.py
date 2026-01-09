import os
import openai
import pandas as pd

openai.api_key = os.getenv("OPENAI_API_KEY")

df = pd.read_csv("disease_data.csv")

def predict_disease(symptoms):
    knowledge = "\n".join(
        [f"Symptoms: {r['Symptoms']}, Disease: {r['Disease']}, Advice: {r['Advice']}" for _, r in df.iterrows()]
    )

    prompt = f'''
You are Aarogya AI, an educational health assistant for Indian students.
User symptoms: "{symptoms}"

Based on the dataset below, predict possible disease and give first-step educational advice.
Dataset:
{knowledge}

Respond in format:
Possible Disease:
First-step Advice:

Add a reminder that this is not professional medical advice.
'''

    response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=200
    )

    text = response.choices[0].message.content
    disease, advice = "Unknown", "Consult a doctor."
    if "First-step Advice" in text:
        disease = text.split("First-step Advice")[0].replace("Possible Disease:", "").strip()
        advice = text.split("First-step Advice:")[1].strip()

    return disease, advice
