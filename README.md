# 🌾 Crop Recommendation System

A machine learning web app that recommends a suitable crop based on soil and weather conditions.
This is the thesis project of **Group 7**, Department of CSE, European University of Bangladesh.

## Features
- Seven inputs, set with sliders
- Recommended crop shown with its Bangla name
- Prediction confidence score

## Inputs
| Input | Range |
|---|---|
| Nitrogen (N) | 0 – 150 |
| Phosphorus (P) | 5 – 150 |
| Potassium (K) | 5 – 210 |
| Soil pH | 3.5 – 10.0 |
| Temperature (°C) | 8 – 45 |
| Humidity (%) | 14 – 100 |
| Rainfall (mm) | 20 – 300 |

## Tech Stack
Python, Streamlit, CatBoost, scikit-learn, NumPy

## Project Structure
```
app.py                              # Streamlit app
best_crop_recommendation_model.pkl  # Model, scaler and label encoder used by the app
crop_recommendation_model.pkl       # Another saved model file (not loaded by app.py)
requirements.txt                    # Python dependencies
.devcontainer/                      # Dev container setup
```

## How to Run
```bash
git clone https://github.com/shadot-Riyad/crop-recommendation.git
cd crop-recommendation
pip install -r requirements.txt
streamlit run app.py
```

## My Role
- Trained the crop recommendation model
- Wrote the application code and built the Streamlit interface
- Prepared the project documentation

AI tools were used as an assistant during development.

## Team
Group 7
