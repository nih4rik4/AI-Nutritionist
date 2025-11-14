# Streamlit app for AI Nutritionist
# This app can train the model (if artifacts missing) or load saved artifacts, predict calorie needs for a user, and recommend top-5 foods.

import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt

DATA_DIR = '.'
FOODS_CSV = os.path.join(DATA_DIR, 'foods.csv')
HEALTH_CSV = os.path.join(DATA_DIR, 'health_activity_data.csv')
MODEL_PATH = os.path.join(DATA_DIR, 'trained_model.pkl')
SCALER_PATH = os.path.join(DATA_DIR, 'scaler.pkl')
RECS_PATH = os.path.join(DATA_DIR, 'final_recommendations.csv')

st.set_page_config(page_title='AI Nutritionist', layout='wide')
st.title('AI Nutritionist — Calorie Prediction & Food Recommendation')

# Initialize session state
if 'model' not in st.session_state:
    st.session_state['model'] = None
if 'scaler' not in st.session_state:
    st.session_state['scaler'] = None

# Utility helpers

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
        if any(k in s for k in ['sedentary','low', '1.2']):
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


def compute_bmr_simple(weight_kg, height_m, age, sex):
    try:
        weight_kg = float(weight_kg)
        height_m = float(height_m)
        age = float(age)
        h_cm = height_m * 100
        sex = str(sex).lower()
        
        if weight_kg <= 0 or height_m <= 0 or age <= 0:
            return 2000  # Default value if invalid inputs
            
        if sex in ['female','f','woman']:
            return 10*weight_kg + 6.25*h_cm - 5*age - 161
        if sex in ['male','m','man']:
            return 10*weight_kg + 6.25*h_cm - 5*age + 5
        return 10*weight_kg + 6.25*h_cm - 5*age  # Default formula for other
    except Exception as e:
        st.error(f"Error calculating BMR: {str(e)}")
        return 2000  # Default value if calculation fails


def find_image_col(df):
    for c in ['image','image_url','img','photo','picture','image_link','Image','Image_URL']:
        if c in df.columns:
            return c
    return None


def slugify(name: str) -> str:
    # simple slug: lowercase, keep alnum, replace spaces and punctuation with underscore
    import re
    s = name.lower()
    s = re.sub(r"[^a-z0-9]+", '_', s)
    s = s.strip('_')
    return s


def find_local_image_for_name(name: str, images_dir: str):
    # look for common extensions
    exts = ['.jpg', '.jpeg', '.png', '.webp', '.gif']
    base = slugify(name)
    for ext in exts:
        p = os.path.join(images_dir, base + ext)
        if os.path.exists(p):
            return p
    # try contains match
    if os.path.isdir(images_dir):
        for f in os.listdir(images_dir):
            fn = f.lower()
            if base in fn:
                return os.path.join(images_dir, f)
    return None


def get_image_for_food_row(row, foods_df):
    # prefer explicit image column from foods_df
    img_col = find_image_col(foods_df)
    if img_col and pd.notnull(row.get(img_col, None)) and str(row.get(img_col)).strip() != '':
        return row.get(img_col)
    # fallback to local images folder under DATA_DIR/images
    images_dir = os.path.join(DATA_DIR, 'images')
    name_candidates = []
    # common name columns
    for c in ['Food Items', 'name', 'Name', 'food', 'food_name']:
        if c in foods_df.columns:
            name_candidates.append(c)
    # try first candidate present in row
    for c in name_candidates:
        if c in row.index:
            local = find_local_image_for_name(str(row[c]), images_dir)
            if local:
                return local
    # nothing found
    return None


@st.cache_data
def load_data():
    foods = pd.read_csv(FOODS_CSV)
    health = pd.read_csv(HEALTH_CSV)
    return foods, health


def preprocess_health(health):
    df = health.copy()
    col_weight = find_col(df, ['weight_kg', 'weight', 'Weight_kg', 'body_weight'])
    col_height = find_col(df, ['height_cm', 'height', 'Height_cm', 'height_m'])
    col_age = find_col(df, ['age', 'Age'])
    col_sex = find_col(df, ['sex', 'gender', 'Sex', 'Gender'])
    col_activity = find_col(df, ['activity_level', 'activity', 'Activity', 'activity_factor'])

    # height
    if col_height is not None:
        if df[col_height].dropna().max() > 3:
            df['height_m'] = df[col_height] / 100.0
        else:
            df['height_m'] = df[col_height]
    else:
        df['height_m'] = np.nan

    # weight
    if col_weight is not None:
        df['weight_kg'] = df[col_weight]
    else:
        df['weight_kg'] = np.nan

    # age and sex
    if col_age is not None:
        df['age'] = df[col_age]
    else:
        df['age'] = df.get('age', 30)
    if col_sex is not None:
        df['sex'] = df[col_sex].fillna('other').astype(str).str.lower()
    else:
        df['sex'] = df.get('sex', 'other')

    # activity
    if col_activity is not None:
        df['activity_factor'] = df[col_activity].apply(map_activity)
    else:
        df['activity_factor'] = 1.2

    df['BMI'] = df.apply(lambda r: (r['weight_kg'] / (r['height_m']**2)) if pd.notnull(r['weight_kg']) and pd.notnull(r['height_m']) and r['height_m']>0 else np.nan, axis=1)
    df['BMR'] = df.apply(lambda r: compute_bmr_simple(r['weight_kg'], r['height_m'], r['age'], r['sex']) if pd.notnull(r['weight_kg']) and pd.notnull(r['height_m']) else np.nan, axis=1)
    df['TDEE'] = df['BMR'] * df['activity_factor']

    possible_goal_col = find_col(df, ['calorie_goal', 'daily_calories', 'calories', 'maintenance_calories', 'calories_per_day'])
    if possible_goal_col is not None:
        df['calorie_goal'] = pd.to_numeric(df[possible_goal_col], errors='coerce').fillna(df['TDEE'])
    else:
        df['calorie_goal'] = df['TDEE']

    df['protein_target_g'] = df['weight_kg'] * 1.0
    df['protein_cals'] = df['protein_target_g'] * 4
    df['fat_cals'] = df['calorie_goal'] * 0.25
    df['fat_target_g'] = df['fat_cals'] / 9
    df['carb_cals'] = df['calorie_goal'] - (df['protein_cals'] + df['fat_cals'])
    df['carb_target_g'] = df['carb_cals'] / 4

    # fill numeric medians
    numeric_cols = ['age','weight_kg','height_m','BMI','BMR','activity_factor','TDEE','calorie_goal']
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
            df[c] = df[c].fillna(df[c].median())

    df['sex_cat'] = df['sex'].astype(str).str.lower().map(lambda s: 1 if s in ['male','m','man'] else (0 if s in ['female','f','woman'] else 2))

    feature_cols = ['age','sex_cat','weight_kg','height_m','BMI','activity_factor','BMR','TDEE']
    X = df[feature_cols].copy()
    y = df['calorie_goal'].astype(float).copy()
    return df, X, y, feature_cols


@st.cache_data
def train_and_save_model(force_retrain=False):
    foods, health = load_data()
    model_exists = os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)
    if model_exists and not force_retrain:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return model, scaler, None

    df, X, y, feature_cols = preprocess_health(health)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # Linear baseline
    lr = LinearRegression()
    lr.fit(X_train, y_train)

    # Random Forest with a modest grid (balance time vs performance)
    rf = RandomForestRegressor(random_state=42)
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [8, 12, None],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }
    grid = GridSearchCV(rf, param_grid, cv=3, scoring='r2', n_jobs=-1, verbose=0)
    grid.fit(X_train, y_train)
    best_rf = grid.best_estimator_

    # Evaluate
    y_pred_lr = lr.predict(X_test)
    y_pred_rf = best_rf.predict(X_test)
    lr_mae = mean_absolute_error(y_test, y_pred_lr)
    rf_mae = mean_absolute_error(y_test, y_pred_rf)
    lr_r2 = r2_score(y_test, y_pred_lr)
    rf_r2 = r2_score(y_test, y_pred_rf)

    best_model = best_rf if rf_r2 >= lr_r2 else lr

    # save
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    stats = {
        'lr_mae': lr_mae, 'rf_mae': rf_mae, 'lr_r2': lr_r2, 'rf_r2': rf_r2, 'best': 'RandomForest' if rf_r2>=lr_r2 else 'LinearRegression'
    }
    return best_model, scaler, stats


def find_calorie_col(foods):
    for c in ['calories','cal_per_serving','calories_per_serving','calories_per_100g','kcal']:
        if c in foods.columns:
            return c
    # attempt to compute
    prot = next((c for c in foods.columns if 'protein' in c.lower()), None)
    carbs = next((c for c in foods.columns if 'carb' in c.lower()), None)
    fat = next((c for c in foods.columns if 'fat' in c.lower()), None)
    if prot and carbs and fat:
        foods['calories_calc'] = foods[prot].fillna(0)*4 + foods[carbs].fillna(0)*4 + foods[fat].fillna(0)*9
        return 'calories_calc'
    return None


def recommend_foods(pred_cal, foods, cal_col, k=5):
    foods = foods.copy()
    foods['cal_diff'] = (foods[cal_col].astype(float).fillna(0) - pred_cal).abs()
    top = foods.nsmallest(k, 'cal_diff')
    return top


def get_meal_keywords():
    """Return dictionary of meal type keywords"""
    return {
        'Breakfast': [
            'eggs', 'pancake', 'waffle', 'toast', 'oatmeal', 'porridge',
            'yogurt', 'milk', 'cereal', 'granola', 'muffin', 'bagel', 
            'croissant', 'danish', 'coffee', 'tea', 'juice', 'smoothie',
            'idli', 'dosa', 'paratha'
        ],
        'Lunch': [
            'sandwich', 'wrap', 'roll', 'sub', 'panini', 'soup', 'salad',
            'bowl', 'quinoa', 'taco', 'vada pav', 'pav bhaji', 'thali',
            'bento', 'grilled cheese', 'tuna', 'chicken salad', 'hummus',
            'burger', 'pizza slice', 'rice bowl', 'noodle bowl'
        ],
        'Dinner': [
            'steak', 'fish', 'chicken', 'salmon', 'tofu', 'shrimp',
            'rice', 'pasta', 'noodles', 'potato', 'roasted', 'grilled',
            'baked', 'steamed', 'curry', 'stir-fry', 'casserole',
            'lasagna', 'biryani', 'naan', 'roti', 'dal'
        ],
        'Snack': [
            'chips', 'crackers', 'popcorn', 'nuts', 'cookie', 'muffin',
            'cake', 'ice cream', 'fruit', 'yogurt', 'granola bar',
            'protein bar', 'pretzel', 'trail mix', 'dried fruit',
            'smoothie', 'protein shake', 'juice'
        ]
    }

def get_specific_categorization():
    """Return dictionary of specific food categorizations"""
    return {
        'ice cream': 'Snack',
        'hot dog': 'Lunch',
        'french fries': 'Lunch',
        'garlic bread': 'Dinner',
        'cupcake': 'Snack',
        'donut': 'Snack',
        'waffles': 'Breakfast',
        'butternaan': 'Dinner',
        'grilled cheese sandwich': 'Lunch',
        'vada pav': 'Lunch',
        'red velvet cake': 'Snack',
        'strawberry shortcake': 'Snack',
        'hot tea': 'Breakfast',
        'iced tea': 'Snack',
        'espresso coffee': 'Breakfast',
        'instant coffee': 'Breakfast'
    }

def categorize_food_by_meal(food_name):
    """Categorize foods into appropriate meal types."""
    food_lower = food_name.lower()
    
    # Check specific categorization first
    specific_cats = get_specific_categorization()
    if food_lower in specific_cats:
        return specific_cats[food_lower]
    
    # Check keywords for each meal type
    meal_keywords = get_meal_keywords()
    for meal_type, keywords in meal_keywords.items():
        if any(keyword in food_lower for keyword in keywords):
            return meal_type
    
    return 'Any'  # Default category if no match found
    
    if any(keyword in food_lower for keyword in breakfast_keywords):
        return 'Breakfast'
    elif any(keyword in food_lower for keyword in lunch_keywords):
        return 'Lunch'
    elif any(keyword in food_lower for keyword in dinner_keywords):
        return 'Dinner'
    elif any(keyword in food_lower for keyword in snack_keywords):
        return 'Snack'
    return 'Any'  # Default category if no specific match

def _select_items_for_meal(target_cal, foods, cal_col, meal_type, protein_target=None, carb_target=None, fat_target=None, max_items=3):
    """Smart selection: pick foods appropriate for the meal type whose calories and nutrients sum close to targets."""
    foods = foods.copy()
    foods['calories'] = foods[cal_col].astype(float).fillna(0)
    foods['meal_category'] = foods['Food Items'].apply(categorize_food_by_meal)
    
    # Calculate meal-specific nutrient targets
    meal_multiplier = {
        'Breakfast': 0.25,
        'Lunch': 0.35,
        'Dinner': 0.30,
        'Snack': 0.10
    }.get(meal_type, 0.25)
    
    meal_protein_target = protein_target * meal_multiplier if protein_target else 0
    meal_carb_target = carb_target * meal_multiplier if carb_target else 0
    meal_fat_target = fat_target * meal_multiplier if fat_target else 0
    
    # Filter foods by meal type and reasonable portion size
    suitable_foods = foods[
        (foods['meal_category'].isin([meal_type, 'Any'])) & 
        (foods['calories'] <= target_cal * 0.8)  # Ensure single items don't exceed meal budget
    ].copy()
    
    if suitable_foods.empty:
        return pd.DataFrame()
    
    selected = []
    total_cal = 0
    total_protein = 0
    total_carbs = 0
    total_fat = 0
    
    # Helper function to score food items based on nutritional balance
    def score_food(row):
        # Calculate how well this food fits remaining targets
        cal_fit = 1 - abs(target_cal - (total_cal + row['calories'])) / target_cal
        protein_fit = 1 - abs(meal_protein_target - (total_protein + row['Protein(g)'])) / (meal_protein_target + 0.1)
        carb_fit = 1 - abs(meal_carb_target - (total_carbs + row['Carbs'])) / (meal_carb_target + 0.1)
        fat_fit = 1 - abs(meal_fat_target - (total_fat + row['Fat(g)'])) / (meal_fat_target + 0.1)
        
        # Prioritize foods that help meet nutritional goals
        nutrient_density = (row['Protein(g)'] / (row['calories'] + 1) + 
                          row['Fibre(g)'] / (row['calories'] + 1) * 2 - 
                          row['Freesugar(g)'] / (row['calories'] + 1))
        
        return cal_fit * 0.4 + (protein_fit + carb_fit + fat_fit) * 0.15 + nutrient_density * 0.15
    
    while len(selected) < max_items and not suitable_foods.empty:
        # Score and select best food
        suitable_foods['score'] = suitable_foods.apply(score_food, axis=1)
        best_item = suitable_foods.nlargest(1, 'score').iloc[0]
        
        # Check if adding this would exceed our target by too much
        if remaining_cal - best_item['calories'] < -target_cal * 0.2:
            break
            
        # Add the item and update remaining targets
        selected.append(best_item)
        remaining_cal -= best_item['calories']
        if protein_target:
            remaining_prot -= best_item['Protein(g)']
        if carb_target:
            remaining_carb -= best_item['Carbs']
        if fat_target:
            remaining_fat -= best_item['Fat(g)']
            
        # Remove the selected item from candidates
        suitable_foods = suitable_foods.drop(best_item.name)
        
        # Check if we're close enough to targets
        if (abs(remaining_cal) <= target_cal * 0.1 and
            (not protein_target or abs(remaining_prot) <= protein_target * 0.1) and
            (not carb_target or abs(remaining_carb) <= carb_target * 0.1) and
            (not fat_target or abs(remaining_fat) <= fat_target * 0.1)):
            break
    
    # If nothing was selected but we have suitable foods, pick the closest one
    if len(selected) == 0 and not suitable_foods.empty:
        selected = [suitable_foods.nsmallest(1, 'calories').iloc[0]]
    
    return pd.DataFrame(selected)
    
    # Combine both sets and filter by calorie limit
    suitable_foods = pd.concat([specific_foods, keyword_foods])[
        lambda df: df['calories'] <= target_cal * 1.2
    ].sort_values('calories')
    
    selected = []
    remaining_cal = target_cal
    remaining_prot = protein_target if protein_target else 0
    remaining_carb = carb_target if carb_target else 0
    remaining_fat = fat_target if fat_target else 0
    
    # Score function for food items based on how well they fit remaining targets
    def score_item(row):
        cal_score = abs(remaining_cal - row['calories']) / target_cal
        prot_score = abs(remaining_prot - row['Protein(g)']) / protein_target if protein_target else 0
        carb_score = abs(remaining_carb - row['Carbs']) / carb_target if carb_target else 0
        fat_score = abs(remaining_fat - row['Fat(g)']) / fat_target if fat_target else 0
        return -(cal_score + prot_score + carb_score + fat_score)  # Negative because we want highest score
    
    while len(selected) < max_items and not suitable_foods.empty:
        # Score all remaining suitable foods
        suitable_foods['score'] = suitable_foods.apply(score_item, axis=1)
        best_item = suitable_foods.nlargest(1, 'score').iloc[0]
        
        # If adding this item makes us exceed by too much, stop
        if remaining_cal - best_item['calories'] < -target_cal * 0.2:
            break
            
        selected.append(best_item)
        remaining_cal -= best_item['calories']
        if protein_target:
            remaining_prot -= best_item['Protein(g)']
        if carb_target:
            remaining_carb -= best_item['Carbs']
        if fat_target:
            remaining_fat -= best_item['Fat(g)']
            
        # Remove selected item from candidates
        suitable_foods = suitable_foods.drop(best_item.name)
        
        # If we're within 10% of all targets, that's good enough
        if (abs(remaining_cal) <= target_cal * 0.1 and
            (not protein_target or abs(remaining_prot) <= protein_target * 0.1) and
            (not carb_target or abs(remaining_carb) <= carb_target * 0.1) and
            (not fat_target or abs(remaining_fat) <= fat_target * 0.1)):
            break
    
    # If nothing selected, pick the closest single item
    if len(selected) == 0 and not suitable_foods.empty:
        selected = [suitable_foods.iloc[0]]
        
    return pd.DataFrame(selected)
    return pd.DataFrame(selected)


def generate_meal_plan(pred_cal, foods, cal_col, protein_target_g=None, fat_target_g=None, carb_target_g=None):
    """Generate an optimized daily meal plan with appropriate foods for each meal time.
    
    Considers:
    - Meal-appropriate foods (breakfast foods for breakfast, etc.)
    - Caloric distribution throughout the day
    - Macro nutrient targets if provided
    
    Returns a dict with meals and summary nutrition (calories and available macros if present).
    """
    # Adjusted calorie splits for better distribution
    splits = {
        'Breakfast': 0.25,  # 25% of daily calories
        'Lunch': 0.30,     # 30% of daily calories
        'Dinner': 0.35,    # 35% of daily calories
        'Snack': 0.10      # 10% for snacks
    }
    
    plan = {}
    prot_col = next((c for c in foods.columns if 'protein' in c.lower()), None)
    carb_col = next((c for c in foods.columns if 'carb' in c.lower()), None)
    fat_col = next((c for c in foods.columns if 'fat' in c.lower()), None)

    for meal, frac in splits.items():
        # Calculate target calories for this meal
        target = pred_cal * frac
        
        # Select appropriate items for this meal type
        items = _select_items_for_meal(
            target_cal=target,
            foods=foods,
            cal_col=cal_col,
            meal_type=meal,  # Pass meal type to select appropriate foods
            max_items=3
        )
        
        # Compute meal totals with careful type handling
        meal_cal = items[cal_col].astype(float).sum() if not items.empty else 0.0
        meal_prot = items[prot_col].astype(float).sum() if prot_col and not items.empty else np.nan
        meal_carbs = items[carb_col].astype(float).sum() if carb_col and not items.empty else np.nan
        meal_fat = items[fat_col].astype(float).sum() if fat_col and not items.empty else np.nan
        plan[meal] = {'items': items, 'calories': float(meal_cal), 'protein_g': float(meal_prot) if not np.isnan(meal_prot) else None,
                      'carbs_g': float(meal_carbs) if not np.isnan(meal_carbs) else None,
                      'fat_g': float(meal_fat) if not np.isnan(meal_fat) else None,
                      'target': float(target)}

    # Calculate summary statistics
    total_cal = sum([m['calories'] for m in plan.values()])
    total_prot = sum([m['protein_g'] or 0 for m in plan.values()]) if prot_col else None
    total_carbs = sum([m['carbs_g'] or 0 for m in plan.values()]) if carb_col else None
    total_fat = sum([m['fat_g'] or 0 for m in plan.values()]) if fat_col else None

    # Add percentage of target achieved for each macro
    summary = {
        'total_calories': float(total_cal),
        'target_calories': float(pred_cal),
        'calories_pct': (total_cal / pred_cal) * 100 if pred_cal > 0 else 0,
        'protein_g': total_prot,
        'protein_target_g': protein_target_g if protein_target_g is not None else None,
        'protein_pct': (total_prot / protein_target_g * 100) if protein_target_g and total_prot else None,
        'carbs_g': total_carbs,
        'carbs_target_g': carb_target_g if carb_target_g is not None else None,
        'carbs_pct': (total_carbs / carb_target_g * 100) if carb_target_g and total_carbs else None,
        'fat_g': total_fat,
        'fat_target_g': fat_target_g if fat_target_g is not None else None,
        'fat_pct': (total_fat / fat_target_g * 100) if fat_target_g and total_fat else None,
    }
    return plan, summary


# Sidebar: training controls
st.sidebar.header('Model & Data')
if not os.path.exists(FOODS_CSV) or not os.path.exists(HEALTH_CSV):
    st.sidebar.error('Missing data files. Place `foods.csv` and `health_activity_data.csv` in the app folder.')

retrain = st.sidebar.button('Train / Retrain Model')

if 'model' not in st.session_state:
    st.session_state['model'] = None
    st.session_state['scaler'] = None

if retrain:
    with st.spinner('Training model (may take a while)...'):
        model, scaler, stats = train_and_save_model(force_retrain=True)
    st.session_state['model'] = model
    st.session_state['scaler'] = scaler
    st.sidebar.success('Model trained and saved.')
    if stats:
        st.sidebar.write('Training stats:')
        st.sidebar.json(stats)

# Load model if exists
if st.session_state['model'] is None:
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        st.session_state['model'] = joblib.load(MODEL_PATH)
        st.session_state['scaler'] = joblib.load(SCALER_PATH)

if st.session_state['model'] is None:
    st.info('No trained model loaded. Click "Train / Retrain Model" in the sidebar to train a model from the CSVs.')

# Main UI for prediction
st.header('Predict Daily Calorie Requirement & Health-Based Recommendations')

# Basic Information
st.subheader('Basic Information')
col1, col2 = st.columns(2)
with col1:
    age = st.number_input('Age (years)', min_value=10, max_value=100, value=30)
    sex = st.selectbox('Sex', ['female', 'male', 'other'])
    weight = st.number_input('Weight (kg)', min_value=30.0, max_value=250.0, value=70.0)
with col2:
    height = st.number_input('Height (m)', min_value=1.0, max_value=2.5, value=1.75, format="%.2f")
    activity = st.selectbox('Activity level', ['sedentary','light','moderate','active','very active'])
    activity_map = {'sedentary':1.2,'light':1.375,'moderate':1.55,'active':1.725,'very active':1.9}
    activity_factor = activity_map.get(activity, 1.2)

# Health Parameters
st.subheader('Health Parameters')
col3, col4 = st.columns(2)
with col3:
    systolic = st.number_input('Systolic Blood Pressure (mmHg)', min_value=70, max_value=200, value=120)
    diastolic = st.number_input('Diastolic Blood Pressure (mmHg)', min_value=40, max_value=130, value=80)
    exercise_hrs = st.number_input('Exercise Hours per Week', min_value=0, max_value=40, value=3)
with col4:
    sleep_hrs = st.number_input('Hours of Sleep per Day', min_value=4, max_value=12, value=7)
    heart_disease = st.selectbox('Heart Disease History', ['No', 'Yes'])
    diabetes = st.selectbox('Diabetic Status', ['No', 'Yes'])

# Lifestyle Factors
st.subheader('Lifestyle Factors')
col5, col6 = st.columns(2)
with col5:
    smoking = st.selectbox('Smoking Status', ['Non-smoker', 'Occasional smoker', 'Regular smoker'])
with col6:
    alcohol = st.selectbox('Alcohol Consumption', ['None', 'Light (1-2 drinks/week)', 'Moderate (3-7 drinks/week)', 'Heavy (>7 drinks/week)'])

if st.button('Predict & Recommend'):
    if st.session_state['model'] is None or st.session_state['scaler'] is None:
        st.error('Model and scaler not available. Retrain in the sidebar or ensure artifacts exist.')
    else:
        # prepare input
        bmi = weight / (height**2)
        bmr = compute_bmr_simple(weight, height, age, sex)
        tdee = bmr * activity_factor
        sex_cat = 1 if sex in ['male','m','man'] else (0 if sex in ['female','f','woman'] else 2)
        X_new = pd.DataFrame([{ 'age': age, 'sex_cat': sex_cat, 'weight_kg': weight, 'height_m': height, 'BMI': bmi, 'activity_factor': activity_factor, 'BMR': bmr, 'TDEE': tdee }])
        scaler = st.session_state['scaler']
        model = st.session_state['model']
        X_scaled = scaler.transform(X_new)
        pred_cal = model.predict(X_scaled)[0]
        
        # Comprehensive health analysis
        bp_status = "normal"
        if systolic >= 140 or diastolic >= 90:
            bp_status = "high"
        elif systolic >= 120 or diastolic >= 80:
            bp_status = "elevated"

        # Calculate health risk factors
        health_risks = []
        if bp_status != "normal":
            health_risks.append("blood pressure")
        if bmi >= 25:
            health_risks.append("weight management")
        if sleep_hrs < 7:
            health_risks.append("sleep duration")
        if exercise_hrs < 2.5:
            health_risks.append("physical activity")
        if smoking != "Non-smoker":
            health_risks.append("smoking")
        if alcohol in ["Moderate (3-7 drinks/week)", "Heavy (>7 drinks/week)"]:
            health_risks.append("alcohol consumption")

        # 1. Daily Targets and Health Assessment
        st.header('Your Personalized Health Profile')
        
        # Display key metrics
        col_targets1, col_targets2, col_targets3 = st.columns(3)
        
        with col_targets1:
            st.metric('Daily Calorie Target', f"{pred_cal:.0f} kcal")
            st.metric('BMI', f"{bmi:.1f}")
            
        with col_targets2:
            # Adjust macros based on health conditions
            if diabetes == "Yes":
                protein_pct = 0.30  # Higher protein for diabetics
                carbs_pct = 0.40    # Lower carbs for diabetics
                fat_pct = 0.30      # Moderate healthy fats
            else:
                protein_pct = 0.25  # Standard distribution
                carbs_pct = 0.50
                fat_pct = 0.25
                
            protein_target = (pred_cal * protein_pct) / 4
            carbs_target = (pred_cal * carbs_pct) / 4
            fat_target = (pred_cal * fat_pct) / 9
            
            st.subheader("Macro Targets")
            st.write(f"Protein: {protein_target:.0f}g")
            st.write(f"Carbs: {carbs_target:.0f}g")
            st.write(f"Fats: {fat_target:.0f}g")
            
        with col_targets3:
            st.subheader("Health Status")
            if len(health_risks) == 0:
                st.success("Overall health metrics look good!")
            else:
                st.warning("Areas for attention: " + ", ".join(health_risks))
        
        # Simple health recommendations
        if len(health_risks) > 0:
            st.header('Key Health Tips')
            for risk in health_risks[:3]:  # Show only top 3 most important tips
                st.write(f"• {risk.title()}")
                
        # 3. Daily Meal Plan
        st.header('Your Personalized Meal Plan')
        
        # Load foods and generate meal plan
        foods = pd.read_csv(FOODS_CSV)
        cal_col = find_calorie_col(foods)
        
        if cal_col:
            plan, summary = generate_meal_plan(
                pred_cal=pred_cal,
                foods=foods,
                cal_col=cal_col,
                protein_target_g=protein_target,
                fat_target_g=fat_target,
                carb_target_g=carbs_target
            )
            
            # Display enhanced meal plan
            st.header("📅 Your Personalized Daily Meal Plan")
            st.write(f"Daily Target: **{pred_cal:.0f} calories**")
            
            # Create tabs for each meal
            meal_tabs = st.tabs([f"{meal} ({details['target']:.0f} kcal)" for meal, details in plan.items()])
            
            for tab, (meal, details) in zip(meal_tabs, plan.items()):
                with tab:
                    if not details['items'].empty:
                        # Calculate meal totals
                        meal_cals = details['items'][cal_col].sum()
                        meal_protein = details['items']['Protein(g)'].sum()
                        meal_carbs = details['items']['Carbs'].sum()
                        meal_fat = details['items']['Fat(g)'].sum()
                        
                        # Show meal progress
                        st.progress(min(meal_cals / details['target'], 1.0))
                        st.write(f"Meal calories: {meal_cals:.0f}/{details['target']:.0f} kcal")
                        
                        # Display items in a nice format
                        for _, item in details['items'].iterrows():
                            with st.expander(f"🍽️ {item['Food Items']}"):
                                col1, col2 = st.columns([2, 1])
                                with col1:
                                    st.write("**Nutrients per serving:**")
                                    st.write(f"• Calories: {item[cal_col]:.0f} kcal")
                                    st.write(f"• Protein: {item['Protein(g)']:.1f}g")
                                    st.write(f"• Carbs: {item['Carbs']:.1f}g")
                                    st.write(f"• Fat: {item['Fat(g)']:.1f}g")
                                with col2:
                                    st.write("**Health Profile:**")
                                    if item['Protein(g)'] > 15:
                                        st.write("✓ High protein")
                                    if item['Fibre(g)'] > 5:
                                        st.write("✓ High fiber")
                                    if item['Fat(g)'] < 5:
                                        st.write("✓ Low fat")
                    else:
                        st.warning("No suitable items found for this meal")
            
            # Enhanced nutrition summary
            st.header("🎯 Daily Nutrition Tracking")
            
            # Calculate percentages of targets
            cal_pct = (summary['total_calories'] / pred_cal) * 100
            protein_pct = (summary['protein_g'] / protein_target) * 100
            carbs_pct = (summary['carbs_g'] / carbs_target) * 100
            fat_pct = (summary['fat_g'] / fat_target) * 100
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Total Calories", 
                         f"{summary['total_calories']:.0f} kcal",
                         f"{cal_pct-100:.0f}% {'over' if cal_pct>100 else 'under'} target")
                st.progress(min(cal_pct/100, 1.0))
                
                st.metric("Total Protein", 
                         f"{summary['protein_g']:.0f}g",
                         f"{protein_pct-100:.0f}% {'over' if protein_pct>100 else 'under'} target")
                st.progress(min(protein_pct/100, 1.0))
            
            with col2:
                st.metric("Total Carbs", 
                         f"{summary['carbs_g']:.0f}g",
                         f"{carbs_pct-100:.0f}% {'over' if carbs_pct>100 else 'under'} target")
                st.progress(min(carbs_pct/100, 1.0))
                
                st.metric("Total Fat", 
                         f"{summary['fat_g']:.0f}g",
                         f"{fat_pct-100:.0f}% {'over' if fat_pct>100 else 'under'} target")
                st.progress(min(fat_pct/100, 1.0))
                
            # Add nutritional insights
            st.subheader("💡 Nutritional Insights")
            if cal_pct < 90:
                st.info("Your meal plan is under your calorie target. Consider adding healthy snacks.")
            elif cal_pct > 110:
                st.warning("Your meal plan is over your calorie target. Consider smaller portions.")
                
            if protein_pct < 90:
                st.info("Try to include more protein-rich foods to meet your daily target.")
            if carbs_pct < 90:
                st.info("Consider adding more complex carbohydrates to your meals.")
                
            # Brief health tips
            if len(health_risks) > 0:
                st.subheader("Quick Health Tips")
                for risk in health_risks[:3]:  # Show top 3 most important tips
                    st.write(f"• {risk.title()} needs attention")
        else:
            st.error("Could not find calorie information in the foods database")
            st.write(f"- Protein: {protein_target:.0f}g")
            st.write(f"- Carbohydrates: {carbs_target:.0f}g")
            st.write(f"- Fat: {fat_target:.0f}g")
            
        with col_targets2:
            st.write("Additional Daily Targets:")
            st.write(f"- Fiber: {(carbs_target * 0.15):.0f}g")
            st.write(f"- Free Sugars: <{(carbs_target * 0.1):.0f}g")
            st.write(f"- Cholesterol: <300mg")
            if bp_status in ["elevated", "high"]:
                st.write("- Sodium: <2000mg")
                
        # 2. Health-based recommendations
        st.header('Personalized Health Recommendations 🏥')
        
        # Load food data with nutritional info
        foods_df = pd.read_csv(FOODS_CSV)
        
        # Filter and sort foods based on health conditions
        if bp_status in ["elevated", "high"]:
            st.warning("⚠️ Your blood pressure readings suggest you should focus on low-sodium and low-cholesterol foods.")
            foods_df = foods_df[foods_df['Cholestrol(mg)'] < 50]
        
        if diabetes == 'Yes':
            st.warning("⚠️ Due to diabetic condition, focusing on low-glycemic foods.")
            foods_df = foods_df[foods_df['Carbs'] < 30]
            foods_df = foods_df[foods_df['Freesugar(g)'] < 5]
        
        if heart_disease == 'Yes':
            st.warning("⚠️ Due to heart condition, focusing on heart-healthy foods.")
            foods_df = foods_df[foods_df['Fat(g)'] < 10]
        
        if sleep_hrs < 7:
            st.info("💡 Consider foods rich in magnesium and B-vitamins to support better sleep.")
        
        if exercise_hrs >= 5:
            st.info("💡 Increased protein intake recommended for exercise recovery.")
            foods_df = foods_df.sort_values('protein_g_per_100g', ascending=False)
        
        # Display health-optimized food recommendations
        st.subheader('Recommended Foods Based on Your Health Profile')
        
        # Calculate daily portions
        meals_per_day = 3
        calories_per_meal = pred_cal / meals_per_day
        
        # 3. Recommended Foods Section
        st.header('Recommended Foods Based on Your Health Profile 🥗')
        
        # Filter and sort foods based on health priorities
        healthy_foods = foods_df.copy()
        if exercise_hrs >= 5:
            healthy_foods = healthy_foods[healthy_foods['Protein(g)'] > 10]
        if bp_status in ["elevated", "high"]:
            healthy_foods = healthy_foods[healthy_foods['Cholestrol(mg)'] < 50]
        if diabetes == 'Yes':
            healthy_foods = healthy_foods[healthy_foods['Freesugar(g)'] < 5]
        if heart_disease == 'Yes':
            healthy_foods = healthy_foods[healthy_foods['Fat(g)'] < 10]
            
        # Sort by nutrition density score
        healthy_foods['nutrition_score'] = (
            healthy_foods['Protein(g)'] * 2 + 
            healthy_foods['Fibre(g)'] * 2 - 
            healthy_foods['Freesugar(g)'] * 1.5 - 
            healthy_foods['Fat(g)'] * 0.5
        )
        healthy_foods = healthy_foods.sort_values('nutrition_score', ascending=False)
        
        recommended_foods = healthy_foods.head(10)
        
        # Create a DataFrame for the recommendations table
        table_data = []
        total_calories = 0
        total_protein = 0
        total_carbs = 0
        total_fat = 0
        
        for _, food in recommended_foods.iterrows():
            benefits = []
            if food['Protein(g)'] > 15: benefits.append("High protein")
            if food['Fibre(g)'] > 5: benefits.append("High fiber")
            if food['Cholestrol(mg)'] < 20: benefits.append("Low cholesterol")
            if food['Fat(g)'] < 5: benefits.append("Low fat")
            if food['Calcium(mg)'] > 100: benefits.append("High calcium")
            if food['Freesugar(g)'] < 5: benefits.append("Low sugar")
            
            table_data.append({
                "Food": f"🍽️ {food['Food Items']}",
                "Calories": f"{food['Energy kcal']:.0f} kcal",
                "Protein": f"{food['Protein(g)']:.1f}g",
                "Carbs": f"{food['Carbs']:.1f}g",
                "Fat": f"{food['Fat(g)']:.1f}g",
                "Fiber": f"{food['Fibre(g)']:.1f}g",
                "Benefits": ", ".join(benefits)
            })
            
            # Track totals
            total_calories += food['Energy kcal']
            total_protein += food['Protein(g)']
            total_carbs += food['Carbs']
            total_fat += food['Fat(g)']
        
        # Display the recommendations table
        st.table(pd.DataFrame(table_data))
        
        # Display nutritional totals with progress bars
        st.subheader("Nutritional Totals from Recommendations")
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Total Calories", f"{total_calories:.0f} kcal", f"{(total_calories/pred_cal*100):.0f}% of daily target")
            st.progress(min(total_calories/pred_cal, 1.0))
            
            st.metric("Total Protein", f"{total_protein:.1f}g", f"{(total_protein/protein_target*100):.0f}% of daily target")
            st.progress(min(total_protein/protein_target, 1.0))
            
        with col2:
            st.metric("Total Carbs", f"{total_carbs:.1f}g", f"{(total_carbs/carbs_target*100):.0f}% of daily target")
            st.progress(min(total_carbs/carbs_target, 1.0))
            
            st.metric("Total Fat", f"{total_fat:.1f}g", f"{(total_fat/fat_target*100):.0f}% of daily target")
            st.progress(min(total_fat/fat_target, 1.0))
            
        # Additional health insights
        if total_calories > pred_cal:
            st.warning("⚠️ These recommendations exceed your daily calorie target. Consider smaller portions or alternate choices.")
        elif total_calories < pred_cal * 0.7:
            st.info("💡 These recommendations are well below your daily calorie target. You may want to add more items to your diet.")
        # st.subheader('Lifestyle Recommendations')
        # recommendations = []
        
        # if exercise_hrs < 2.5:
        #     recommendations.append("🏃‍♂️ Consider increasing physical activity to at least 2.5 hours per week.")
        
        # if sleep_hrs < 7:
        #     recommendations.append("😴 Try to get at least 7-8 hours of sleep per night.")
        
        # if smoking != 'Non-smoker':
        #     recommendations.append("🚭 Consider reducing or quitting smoking for better health outcomes.")
        
        # if alcohol in ['Moderate (3-7 drinks/week)', 'Heavy (>7 drinks/week)']:
        #     recommendations.append("🍷 Consider reducing alcohol consumption for better health outcomes.")
        
        # for rec in recommendations:
        #     st.write(rec)

        # # show computed user profile and macro targets
        # user_info = {
        #     'Age': age,
        #     'Sex': sex,
        #     'Weight (kg)': weight,
        #     'Height (m)': height,
        #     'BMI': round(bmi,2),
        #     'BMR': round(bmr,1),
        #     'Activity factor': activity_factor,
        #     'TDEE (est)': round(tdee,1),
        #     'Smoking Status': smoking,
        #     'Alcohol Consumption': alcohol,
        #     'Predicted Calorie Need': round(pred_cal,1)
        # }
        # st.subheader('User profile & targets')
        # st.json(user_info)

        # # compute macro targets
        # protein_target_g = weight * 1.0
        # fat_target_g = (pred_cal * 0.25) / 9
        # carb_target_g = max((pred_cal - (protein_target_g*4 + fat_target_g*9)) / 4, 0)
        # st.write(f"Macro targets — Protein: {protein_target_g:.0f} g, Fat: {fat_target_g:.0f} g, Carbs: {carb_target_g:.0f} g")

        # # load foods and recommend
        # foods = pd.read_csv(FOODS_CSV)
        # # detect calorie column and food name column
        # cal_col = find_calorie_col(foods)
        # name_col = find_col(foods, ['name', 'Name', 'food', 'Food Items', 'food_name'])
        # # fallback to first column if no sensible name column found
        # if name_col is None:
        #     name_col = foods.columns[0] if len(foods.columns) > 0 else None
        # if cal_col is None:
        #     st.error('Foods file does not contain calories or macros to compute calories for recommendation.')
        # else:
        #     # quick top-5 by nearest calories
        #     top5 = recommend_foods(pred_cal, foods, cal_col, k=5)
        #     st.subheader('Top 5 single-item recommendations (closest calories)')
        #     # Display each recommended food with image (if available) and nutrition
        #     cols = st.columns(5)
        #     for i, (_, food_row) in enumerate(top5.iterrows()):
        #         with cols[i]:
        #             img = get_image_for_food_row(food_row, foods)
        #             if img is not None and str(img).strip() != '':
        #                 try:
        #                     st.image(img, use_column_width=True)
        #                 except Exception:
        #                     # if image load fails, show placeholder text
        #                     st.write('(image unavailable)')
        #             # show name and calories
        #             fname = food_row.get(name_col) if name_col in food_row.index else food_row.get('name', '')
        #             st.markdown(f"**{fname}**")
        #             calv = food_row.get(cal_col, '')
        #             st.write(f"{calv} kcal")

#             # generate a full-day meal plan
#             plan, summary = generate_meal_plan(pred_cal, foods, cal_col, protein_target_g, fat_target_g, carb_target_g)
#             st.subheader('Suggested 1-day meal plan')
#             for meal, info in plan.items():
#                 st.markdown(f"**{meal}** — target: {int(info['target'])} kcal, suggested: {int(info['calories'])} kcal")
#                 if not info['items'].empty:
#                     # show items in a small grid with images
#                     rows = []
#                     items = info['items']
#                     n = len(items)
#                     display_cols = st.columns(min(3, n))
#                     for j, (_, r) in enumerate(items.iterrows()):
#                         with display_cols[j % len(display_cols)]:
#                             img = get_image_for_food_row(r, foods)
#                             if img is not None and str(img).strip() != '':
#                                 try:
#                                     st.image(img, use_column_width=True)
#                                 except Exception:
#                                     st.write('(image unavailable)')
#                             fname = r.get(name_col) if name_col in r.index else r.get('name', '')
#                             st.markdown(f"**{fname}**")
#                             st.write(f"{float(r.get(cal_col,0)):.0f} kcal")
#                 else:
#                     st.write('No suitable items found for this meal')

#             st.markdown('**Meal plan summary**')
#             st.write(pd.DataFrame([summary]).rename(columns={'total_calories':'Total calories', 'protein_g':'Protein (g)','carbs_g':'Carbs (g)','fat_g':'Fat (g)'}))

#             # Save personalized recommendations to CSV (per user input record)
#             rec_rows = []
#             for meal, info in plan.items():
#                 for idx, r in info['items'].iterrows():
#                     rec_rows.append({
#                         'meal': meal,
#                         'food_name': r.get(name_col if name_col in r.index else 'name', ''),
#                         'food_image': get_image_for_food_row(r, foods),
#                         'food_calories': float(r.get(cal_col, 0)),
#                         'predicted_cal_need': float(pred_cal),
#                         'user_age': age,
#                         'user_sex': sex,
#                         'user_weight_kg': weight,
#                         'user_height_m': height,
#                         'user_BMI': bmi,
#                         'user_smoking': smoking,
#                         'user_alcohol': alcohol
#                     })
#             if rec_rows:
#                 recs_df = pd.DataFrame(rec_rows)
#                 recs_df.to_csv(RECS_PATH, index=False)
#                 st.success(f'Saved personalized meal plan to `{RECS_PATH}`')

# st.markdown('---')
# st.write('Artifacts:')
# st.write(f'- Model: `{MODEL_PATH}` (exists: {os.path.exists(MODEL_PATH)})')
# st.write(f'- Scaler: `{SCALER_PATH}` (exists: {os.path.exists(SCALER_PATH)})')
# st.write(f'- Recommendations CSV: `{RECS_PATH}` (exists: {os.path.exists(RECS_PATH)})')

