import shap
import pandas as pd
import pickle
import numpy as np
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("data/diabetes.csv")
X = df.drop("Outcome", axis=1)

# Load scaler
with open("model/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

X_scaled = scaler.transform(X)

# ✅ Recreate model instead of loading .h5
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

def create_model(input_shape):
    model = Sequential([
        Dense(16, activation='relu', input_shape=(input_shape,)),
        Dense(8, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    return model

model = create_model(8)
model.load_weights("model/model.weights.h5")

# SHAP
explainer = shap.KernelExplainer(model.predict, X_scaled[:50])

# Explain one instance
shap_values = explainer.shap_values(X_scaled[:1])

# ✅ Fix shape
shap_values_clean = np.squeeze(shap_values)

# ✅ Print contributions nicely
print("Feature Contributions:\n")
for feature, value in zip(X.columns, shap_values_clean):
    print(f"{feature}: {value:.4f}")

# ✅ Plot (use summary plot instead of force_plot)
shap.summary_plot(
    shap_values_clean.reshape(1, -1),
    pd.DataFrame(X.iloc[:1], columns=X.columns)
)

plt.show()