# AI Nutritionist — End-to-end Project

This project contains a Jupyter notebook and a Streamlit app that implement an end-to-end pipeline to predict personalized daily calorie needs and recommend foods from a provided `foods.csv`.

Files added:

- `ai_nutritionist.ipynb` — Full notebook with EDA, preprocessing, feature engineering, modeling, evaluation, and recommendation steps.
- `app.py` — Streamlit application to train/load the model, predict calorie needs for a user, and recommend top-5 foods.
- `requirements.txt` — Python package requirements.
- `final_recommendations.csv` (generated after running the notebook/app) — top-5 foods per user (saved by the notebook).

How to use

1. Install dependencies (prefer a virtual environment):

```powershell
python -m pip install -r requirements.txt
```

2. Run the notebook:

Open `ai_nutritionist.ipynb` in Jupyter and run cells sequentially. The notebook will save `trained_model.pkl`, `scaler.pkl`, and `final_recommendations.csv` in the project root.

3. Run the Streamlit app:

```powershell
streamlit run app.py
```

Notes

- Ensure `foods.csv` and `health_activity_data.csv` are present in the project root before training or running the app.
- The Streamlit app can train the model from the CSVs (sidebar button) or load existing artifacts if available.
- For best accuracy: clean and expand the health dataset with more features, tune the Random Forest parameter grid, and use cross-validation on larger folds.

If you'd like, I can now run the notebook end-to-end and/or start the Streamlit app (train model and produce recommendation outputs).