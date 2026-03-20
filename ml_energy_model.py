import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# 1️⃣ Load CSV
data = pd.read_csv("energy_data.csv")

# 2️⃣ Prepare features & target
X = data[["voltage", "current", "power", "energy"]]
y = data["pf"]

# 3️⃣ Split into train & test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4️⃣ Train linear regression
model = LinearRegression()
model.fit(X_train, y_train)

# 5️⃣ Predict & evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print("MSE:", mse)

# 6️⃣ Save trained model
import joblib
joblib.dump(model, "energy_model.pkl")
print("Model saved as energy_model.pkl")