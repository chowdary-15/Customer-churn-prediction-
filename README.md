# 🛡️ ChurnGuard — Customer Churn Prediction Platform

A machine learning web application that predicts customer churn using a **Random Forest classifier**. Built with **Streamlit**, it gives businesses an intuitive dashboard to identify at-risk customers and take action before they leave.

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 🎯 Features

- **Churn Prediction** — Predicts whether a customer will leave based on their profile
- **Probability Score** — Shows churn probability as a percentage
- **Risk-Based Recommendations** — Actionable steps based on High / Medium / Low risk
- **Interactive Dashboard** — Clean Streamlit UI with dropdowns and real-time results
- **Batch Support** — `utils.py` supports batch predictions via Python

---

## 📊 Model Details

- **Algorithm** — Random Forest Classifier
- **Training Data** — 64,374 customer records (`data/customer_churn_dataset.csv`)
- **Accuracy** — ~85%
- **Train/Test Split** — 80% / 20%
- **Feature Scaling** — StandardScaler

### Input Features Used

| Feature | Description |
|---------|-------------|
| Age | Customer age (years) |
| Tenure | Months with the company |
| Usage Per Month | Days per month customer uses the service |
| Support Calls | Number of support calls made |
| Payment Delay | Months late on payment |
| Subscription Plan | Basic / Standard / Premium |
| Contract Length | Contract duration in months |
| Total Spend | Total money spent ($) |
| Last Contact | Days since last contact |
| Gender | Male / Female |

---

## 📁 Project Structure

```
churn_project/
├── app.py               # Streamlit web application (main entry point)
├── train_model.py       # Script to train and save the ML model
├── test_model.py        # Script to test and evaluate the model
├── utils.py             # ChurnPredictor and DataProcessor utility classes
├── requirements.txt     # Python dependencies
├── README.md            # This file
├── .gitignore           # Git ignore rules
├── models/
│   ├── churn_model.pkl  # Trained Random Forest model (not in repo — generate via train_model.py)
│   └── scaler.pkl       # Fitted StandardScaler (not in repo — generated via train_model.py)
└── data/
    └── customer_churn_dataset.csv  # Training dataset (not in repo)
```

---

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip

### Step 1 — Clone the Repository

```bash
git clone https://github.com/chowdary-15/-Customer-churn-prediction.git
cd -Customer-churn-prediction
```

### Step 2 — Create a Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Add Data & Train the Model

Place your dataset at `data/customer_churn_dataset.csv`, then run:

```bash
python train_model.py
```

This will generate `models/churn_model.pkl` and `models/scaler.pkl`.

### Step 5 — Run the App

```bash
streamlit run app.py
```

The app will open at **http://localhost:8501**

---

## 🚀 How to Use

1. Open the app in your browser
2. Go to the **🎯 Predict Churn** tab
3. Fill in all customer details (Age, Tenure, Usage, etc.)
4. Click **✅ Check Now**
5. View the churn probability and recommended actions

### Risk Levels & Actions

| Risk | Probability | Action |
|------|-------------|--------|
| 🔴 High | > 70% | Call customer within 24 hrs, offer discount |
| 🟡 Medium | 50–70% | Send retention email, offer upgrade |
| 🔵 Low-Medium | 30–50% | Monitor, send promotions |
| 🟢 Low | < 30% | Maintain service, upsell opportunities |

---

## 🧪 Testing

```bash
python test_model.py
```

---

## 🔧 Using `utils.py` Programmatically

```python
from utils import ChurnPredictor, get_churn_recommendations

predictor = ChurnPredictor('models/churn_model.pkl', 'models/scaler.pkl')

result = predictor.predict({
    'age': 35,
    'tenure': 12,
    'monthly_charges': 65.0,
    'total_charges': 780.0,
    'gender_encoded': 0,
    'contract_encoded': 0,
    'internet_encoded': 0
})

print(result)
# {'prediction': 'No Churn', 'churn_probability': 0.25, ...}
```

---

## 🚀 Deployment

### Streamlit Cloud (Easiest)
1. Push code to GitHub
2. Go to [streamlit.io/cloud](https://streamlit.io/cloud)
3. Connect your repo and deploy

### Render / Railway
- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app.py --server.port $PORT`

---

## ⚠️ Troubleshooting

**Model file not found**
```bash
# Make sure you've run the training script first
python train_model.py
ls models/   # Should show churn_model.pkl and scaler.pkl
```

**Port already in use**
```bash
streamlit run app.py --server.port 8502
```

**Import errors**
```bash
pip install --upgrade -r requirements.txt
```

---

## 📈 Future Improvements

- [ ] Add analytics dashboard with charts
- [ ] Batch CSV upload for bulk predictions
- [ ] Model retraining pipeline
- [ ] SHAP values for prediction explainability
- [ ] Email alerts for high-risk customers

---

## 📄 License

MIT License — free to use and modify.

---

**Version**: 2.0 | **Status**: ✅ Production Ready
