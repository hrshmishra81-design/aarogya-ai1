
import os
import openai
import pandas as pd

openai.api_key = os.getenv("OPENAI_API_KEY")

df = pd.read_csv("disease_data.csv")


def predict_disease(symptoms):
    # First: try simple dataset matching
    for _, row in df.iterrows():
        if any(word.lower() in row["Symptoms"].lower() for word in symptoms.split()):
            return row["Disease"], row["Advice"]

    # Prepare dataset knowledge
    knowledge = "\n".join(
        [
            f"Symptoms: {r['Symptoms']}, Disease: {r['Disease']}, Advice: {r['Advice']}"
            for _, r in df.iterrows()
        ]
    )

    prompt = f"""
You are Aarogya AI, an educational health assistant.

User symptoms:
{symptoms}

Based ONLY on the dataset below, identify the closest matching disease.
If symptoms do not match clearly, choose the closest one.

Dataset:
{knowledge}

Reply strictly in this format:
Disease: <disease name>
Advice: <first-step educational advice>

End with:
This is not professional medical advice.
"""

    response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=200
    )

    text = response.choices[0].message.content

    disease = "Unknown"
    advice = "Consult a qualified doctor."

    for line in text.split("\n"):
        if "disease" in line.lower():
            disease = line.split(":")[-1].strip()
        if "advice" in line.lower():
            advice = line.split(":")[-1].strip()

    return disease, advice
