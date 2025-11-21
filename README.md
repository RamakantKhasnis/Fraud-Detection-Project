# Fraud Detection in Banking

A complete Machine Learning project that detects fraudulent transactions using a prediction API and a simple frontend interface. This project includes:

* **Backend (Flask API)**
* **Machine Learning Model (Dummy model for demo / replaceable with real model)**
* **Frontend (HTML/JS UI for predictions)**
* **Virtual Environment Setup**
* **GitHub Deployment Instructions**

---

## 🚀 Features

* Predicts whether a transaction is **Fraud** or **Not Fraud**
* REST API built using **Flask**
* Simple Web Interface using **HTML + JavaScript**
* CORS Enabled for frontend-backend connection
* Dummy ML model created for demonstration (RandomForest + Scaler)
* Easy to replace with actual ML model

---

## 📁 Project Structure

```
Fraud Detection in Banking/
│
├── api/
│   ├── app.py                # Flask backend API
│
├── models/
│   ├── model.joblib          # ML model bundle (dummy or real)
│
├── frontend/
│   ├── index.html            # Simple prediction UI
│
├── create_dummy_model.py     # Script to generate a dummy model
├── requirements.txt          # Dependencies
└── README.md                 # Documentation
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the repo

```
git clone https://github.com/<your-username>/<repo-name>.git
cd "Fraud Detection in Banking"
```

### 2️⃣ Create Virtual Environment (Python 3.11)

```
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3️⃣ Install Dependencies

```
pip install -r requirements.txt
```

If `requirements.txt` not used:

```
pip install flask flask-cors numpy pandas scikit-learn joblib imbalanced-learn
```

---

## 🧠 Machine Learning Model

A dummy model is included for demonstration:

* RandomForestClassifier
* StandardScaler
* 10 Features (f0 to f9)

To recreate the dummy model:

```
python create_dummy_model.py
```

This generates:

```
models/model.joblib
```

You can replace this with your full trained model.

---

## 🖥️ Running the Backend (Flask API)

```
python api/app.py
```

Output should show:

```
Running on http://127.0.0.1:5001
```

---

## 🌐 Running the Frontend

Open `frontend/index.html` in any browser.

Enter values for features `f0 ... f9` and click **Predict**.

This sends a POST request to:

```
http://127.0.0.1:5001/predict
```

---

## 📡 API Documentation

### **POST /predict**

**Request Body:**

```json
{
  "f0": 1,
  "f1": 2,
  "f2": 3,
  "f3": 4,
  "f4": 5,
  "f5": 6,
  "f6": 7,
  "f7": 8,
  "f8": 9,
  "f9": 10
}
```

**Response:**

```json
{
  "prediction": 0
}
```

Where:

* `0` = Not Fraud
* `1` = Fraud

---

## 🧩 Technologies Used

* **Python 3.11**
* **Flask**
* **Flask-CORS**
* **scikit-learn**
* **numpy / pandas**
* **joblib**
* **HTML + JavaScript**

---

## 📝 Future Enhancements

* Replace dummy model with real ML model
* Add authentication to the API
* Add advanced UI with charts & analytics
* Deploy on Render/Heroku/AWS

---

## 🤝 Contributing

Pull requests are welcome! For major changes, open an issue to discuss your idea.

---

## 📄 License

MIT License

---

## ⭐ Support

If you found this project helpful, consider giving it a star on GitHub!
