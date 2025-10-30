import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

# ----------------------------
# Step 1: Generate synthetic data
# ----------------------------
np.random.seed(42)
n_samples = 1000

data = {
    "patient_id": range(1, n_samples+1),
    "age": np.random.randint(10, 90, n_samples),
    "gender": np.random.choice(["Male", "Female"], n_samples),
    "has_diabetes": np.random.choice([0,1], n_samples, p=[0.7,0.3]),
    "has_hypertension": np.random.choice([0,1], n_samples, p=[0.6,0.4]),
    "has_cardiac_history": np.random.choice([0,1], n_samples, p=[0.8,0.2]),
    "heart_rate": np.random.randint(50, 150, n_samples),
    "systolic_bp": np.random.randint(80, 180, n_samples),
    "diastolic_bp": np.random.randint(50, 120, n_samples),
    "respiratory_rate": np.random.randint(10, 40, n_samples),
    "spO2": np.random.randint(70, 100, n_samples),
    "temperature": np.random.uniform(35, 41, n_samples).round(1)
}

df = pd.DataFrame(data)

# Function to assign severity
def assign_severity(row):
    vitals_high_risk = row['spO2'] < 90 or row['heart_rate'] > 140 or row['systolic_bp'] < 85
    vitals_medium_risk = row['spO2'] < 95 or row['heart_rate'] > 120 or row['systolic_bp'] < 100
    history_risk = row['has_diabetes'] + row['has_hypertension'] + row['has_cardiac_history']
    
    if vitals_high_risk or (history_risk >= 2 and vitals_medium_risk):
        return 'High-risk'
    elif vitals_medium_risk or history_risk == 1:
        return 'Medium-risk'
    else:
        return 'Low-risk'

df['severity_level'] = df.apply(assign_severity, axis=1)

print("Sample of generated data:")
print(df.head())

# ----------------------------
# Step 2: Train Random Forest Model
# ----------------------------
# Encode gender
df['gender'] = LabelEncoder().fit_transform(df['gender'])  # Male=1, Female=0

# Features and target
X = df[['age','gender','has_diabetes','has_hypertension','has_cardiac_history',
        'heart_rate','systolic_bp','diastolic_bp','respiratory_rate','spO2','temperature']]
y = df['severity_level']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("\nClassification report on test data:")
print(classification_report(y_test, y_pred))

# ----------------------------
# Step 3: Predict new patient(s)
# ----------------------------
new_patient = pd.DataFrame({
    'age':[65],
    'gender':[1],  # Male
    'has_diabetes':[1],
    'has_hypertension':[0],
    'has_cardiac_history':[0],
    'heart_rate':[130],
    'systolic_bp':[95],
    'diastolic_bp':[60],
    'respiratory_rate':[25],
    'spO2':[92],
    'temperature':[38.2]
})

predicted_severity = model.predict(new_patient)[0]
print("\nPredicted severity level for new patient:", predicted_severity)
