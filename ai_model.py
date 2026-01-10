
import os
import openai
import pandas as pd

openai.api_key = os.getenv("OPENAI_API_KEY")

# Load dataset once
df = pd.read_csv("disease_data.csv")

def predict_disease(symptoms):
    # Convert dataset to structured text
    dataset_text = ""
    for _, row in df.iterrows():
        dataset_text += (
            f"Disease: {row['Disease']}\n"
            f"Symptoms: {row['Symptoms']}\n"
            f"Advice: {row['Advice']}\n\n"
        )

    prompt = f"""
You are an educational medical classifier.

TASK:
1. Compare the user's symptoms ONLY with the diseases listed below.
2. Select the SINGLE BEST MATCH.
3. Do NOT invent diseases.
4. If no disease matches clearly, say "Unknown".

USER SYMPTOMS:
{symptoms}

DISEASE DATABASE:
{dataset_text}

Respond in EXACTLY this format (no extra text):

Disease: <disease name>
Advice: <first-step advice>
Disclaimer: This is not professional medical advice.
"""

    response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,   # VERY IMPORTANT (prevents randomness)
        max_tokens=200
    )

    result = response.choices[0].message.content.strip()

    disease = "Unknown"
    advice = "Please consult a doctor."

    for line in result.split("\n"):
        if line.startswith("Disease:"):
            disease = line.replace("Disease:", "").strip()
        elif line.startswith("Advice:"):
            advice = line.replace("Advice:", "").strip()

    return disease, advice
