import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Load dataset
data = fetch_california_housing()
X = data.data
y = data.target

# Convert to DataFrame
df = pd.DataFrame(X, columns=data.feature_names)
df['Price'] = y

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# ---------------- USER INPUT ----------------
print("Enter house details:")
area = float(input("Enter area (sq.ft): "))
rooms = float(input("Enter number of rooms: "))

# Approximate mapping to dataset features
sample = [[
    5.0,        # Median Income (assumed)
    20,         # House Age
    rooms,      # Avg Rooms (user input)
    1.0,        # Avg Bedrooms
    300,        # Population
    3.0,        # Occupancy
     37.0,       # Latitude
    -122.0      # Longitude
]]

# Prediction
prediction = model.predict(sample)

# Convert to INR
price_usd = prediction[0] * 100000
price_inr = price_usd * 83

print("\n--- Estimated House Price ---")
print(f"₹ {price_inr/100000:.2f} Lakhs")

# ---------------- ACCURACY ----------------
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print(f"R2 Score: {r2:.2f}")

# ---------------- GRAPH ----------------
plt.figure()
plt.scatter(df['MedInc'], df['Price'])
plt.xlabel("Median Income")
plt.ylabel("House Price")
plt.title("Income vs House Price")
plt.show()