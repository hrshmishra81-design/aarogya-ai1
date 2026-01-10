from flask import Flask, render_template, request, jsonify
from ai_model import predict_disease

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    symptoms = request.form.get('symptoms')

    disease, advice = predict_disease(symptoms)

    return jsonify({
        "disease": disease,
        "advice": advice
    })

if __name__ == '__main__':
   app.run()
