"""Simplified pipeline script that matches the app's feature set."""

import os
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
health_path = os.path.join(DATA_DIR, 'health_activity_data.csv')

if not os.path.exists(health_path):
    raise FileNotFoundError('Ensure health_activity_data.csv is present in the project directory')

health = pd.read_csv(health_path)

# Feature engineering helpers
def find_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def map_activity(x):
    try:
        if pd.isna(x):
            return 1.2
        s = str(x).lower()
        if any(k in s for k in ['sedentary','low','1.2']):
            return 1.2
        if any(k in s for k in ['light','lightly','1.375']):
            return 1.375
        if any(k in s for k in ['moderate','moderately','1.55']):
            return 1.55
        if any(k in s for k in ['active','very active','1.725']):
            return 1.725
        if any(k in s for k in ['extreme','athlete','1.9']):
            return 1.9
        val = float(x)
        if 1.0 <= val <= 3.0:
            return val
    except Exception:
        pass
    return 1.2

def compute_bmr(df):
    w = df['weight_kg']
    h = df['height_m'] * 100  # convert to cm
    age = df['age']
    is_female = df['sex_cat'] == 0
    is_male = df['sex_cat'] == 1
    
    bmr = pd.Series(np.zeros(len(df)), index=df.index)
    bmr[is_female] = 10*w[is_female] + 6.25*h[is_female] - 5*age[is_female] - 161
    bmr[is_male] = 10*w[is_male] + 6.25*h[is_male] - 5*age[is_male] + 5
    bmr[~(is_female | is_male)] = 10*w[~(is_female | is_male)] + 6.25*h[~(is_female | is_male)] - 5*age[~(is_female | is_male)]
    return bmr

# Prepare features
col_weight = find_col(health, ['weight_kg', 'weight', 'Weight_kg', 'body_weight'])
col_height = find_col(health, ['height_cm', 'height', 'Height_cm', 'height_m'])
col_age = find_col(health, ['age', 'Age'])
col_sex = find_col(health, ['sex', 'gender', 'Sex', 'Gender'])
col_activity = find_col(health, ['activity_level', 'activity', 'Activity', 'activity_factor'])

# Create DataFrame with standardized column names
df = pd.DataFrame()
df['weight_kg'] = pd.to_numeric(health[col_weight], errors='coerce')
height_data = pd.to_numeric(health[col_height], errors='coerce')
if 'cm' in col_height.lower():
    df['height_m'] = height_data / 100.0
else:
    df['height_m'] = height_data
df['age'] = pd.to_numeric(health[col_age], errors='coerce')

# Convert sex to categorical
sex_map = {'f': 0, 'female': 0, 'woman': 0, 'm': 1, 'male': 1, 'man': 1}
df['sex_cat'] = health[col_sex].str.lower().map(sex_map).fillna(2)

if col_activity is not None:
    df['activity_factor'] = health[col_activity].apply(map_activity)
else:
    df['activity_factor'] = 1.2

# Add engineered features that match the app
df['BMI'] = df['weight_kg'] / (df['height_m']**2)
df['BMR'] = compute_bmr(df)
df['TDEE'] = df['BMR'] * df['activity_factor']

# Prepare features and target
X = df[['age', 'sex_cat', 'weight_kg', 'height_m', 'BMI', 'activity_factor', 'BMR', 'TDEE']]
y = df['TDEE'] * (1 + np.random.normal(0, 0.05, size=len(df)))  # Target with 5% noise

# Remove any rows with NaN values
mask = ~(X.isna().any(axis=1) | pd.isna(y))
X = X[mask]
y = y[mask]

print(f"Data prepared for modeling. X shape: {X.shape}")

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, 'scaler.pkl')
print("Saved scaler to scaler.pkl")

# Train model
model = ElasticNet(alpha=0.01, l1_ratio=0.5, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Model Performance - MAE: {mae:.2f}, R2: {r2:.4f}")

# Save model
joblib.dump(model, 'trained_model.pkl')
print("Saved model to trained_model.pkl")

# Save sample recommendations
foods = pd.read_csv(os.path.join(DATA_DIR, 'foods.csv'))
foods['calories_per_100g'] = pd.to_numeric(foods['calories_per_100g'], errors='coerce')
foods = foods.dropna(subset=['calories_per_100g'])
foods = foods.sort_values('calories_per_100g', ascending=False)
foods.to_csv('final_recommendations.csv', index=False)
print(f"Saved recommendations to {os.path.join(DATA_DIR, 'final_recommendations.csv')}")