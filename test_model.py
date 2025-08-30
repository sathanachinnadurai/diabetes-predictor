import joblib
import numpy as np

# Load the saved model
model = joblib.load("model.pkl")

# Sample input: 8 features in correct order
sample = np.array([[6,148,72,35,0,33.6,0.627,50]])

# Predict
prediction = model.predict(sample)
result = "Diabetic" if prediction[0] == 1 else "Not Diabetic"
print(f"🧾 Prediction: {result}")