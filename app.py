from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Memuat model dan scaler
with open('model.pkl', 'rb') as file:
    model = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

model_names = ['Decision Tree', 'SVC']

@app.route('/')
def index():
    return render_template('index.html', model_names=model_names)

@app.route('/predict', methods=['POST'])
def predict():
    selected_model = request.form['model']
    
    # Mengambil data dari HTML form (sesuai gambar yang kamu kirim)
    data = {
        'Pregnancies': int(request.form['pregnancies']),
        'Glucose': int(request.form['glucose']),
        'BloodPressure': int(request.form['blood_pressure']),
        'SkinThickness': int(request.form['skin_thickness']),
        'Insulin': int(request.form['insulin']),
        'BMI': float(request.form['bmi']),
        'DiabetesPedigreeFunction': float(request.form['diabetes_pedigree']),
        'Age': int(request.form['age'])
    }
    
    input_data = pd.DataFrame(data, index=[0])
    
    # Ambil model berdasarkan pilihan (Safety check jika model bukan list)
    if isinstance(model, list):
        selected_model_idx = model_names.index(selected_model)
        selected_model_obj = model[selected_model_idx]
    else:
        selected_model_obj = model # Fallback jika model di pkl hanya ada 1
        
    input_data_scaled = scaler.transform(input_data)
    
    # Melakukan prediksi
    prediction = selected_model_obj.predict(input_data_scaled)
    
    if prediction[0] == 1:
        prediction_result = 'Diabetic'
    else:
        prediction_result = 'Non-Diabetic'
        
    return render_template("index.html", model_names=model_names, prediction=prediction_result)

if __name__ == '__main__':
    app.run(debug=True)