# 🩺 Patient Severity Prediction Model

This project predicts **patient severity levels** — High, Medium, or Low risk — based on medical history and vital signs using a **Random Forest Classifier**.

---

##  Overview

The model simulates triage logic for healthcare systems by analyzing patient data such as:
- Heart rate  
- Blood pressure  
- SpO2  
- Temperature  
- Underlying conditions (diabetes, hypertension, cardiac history)

It generates a **synthetic dataset**, trains the model, and predicts severity for new patients.

---

##  Model Workflow

1. **Data Generation:** Randomly creates 1,000 patient records with vitals and medical history.  
2. **Feature Engineering:** Encodes categorical features and calculates severity using rules.  
3. **Model Training:** Uses a `RandomForestClassifier` to predict severity levels.  
4. **Evaluation:** Prints a classification report.  
5. **Prediction:** Allows prediction for new patient input.

---

##  Tech Stack

- **Python 3.9+**
- **pandas**, **numpy**
- **scikit-learn**

---

##  Installation

1. Clone the repo:
   ```bash
   git clone https://github.com/Vrushphadatre/severity-prediction-model.git
   cd severity-prediction-model
