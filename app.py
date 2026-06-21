# app.py

from flask import Flask, request, render_template
import joblib
import numpy as np

# Inisialisasi aplikasi Flask
app = Flask(__name__)

# Muat model dan label encoder yang sudah disimpan
model = joblib.load('model_random_forest.pkl')
le = joblib.load('label_encoder.pkl')

# Route untuk halaman utama (menampilkan form)
@app.route('/')
def home():
    return render_template('index.html')

# Route untuk menerima data dan melakukan prediksi
@app.route('/predict', methods=['POST'])
def predict():
    # Ambil semua data dari form HTML dan ubah ke float
    input_features = [float(x) for x in request.form.values()]
    
    # Ubah list menjadi array numpy untuk prediksi
    final_features = [np.array(input_features)]
    
    # Lakukan prediksi
    prediction_encoded = model.predict(final_features)
    
    # Ubah hasil prediksi dari angka kembali ke nama kelas
    prediction_label = le.inverse_transform(prediction_encoded)[0]
    
    # Tampilkan halaman hasil dengan hasil prediksi
    return render_template('result.html', prediction_result=prediction_label)

if __name__ == '__main__':
    app.run(debug=True)