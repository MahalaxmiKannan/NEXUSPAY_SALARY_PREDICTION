import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

# Load the dataset
df = pd.read_csv("salaries.csv")

# Drop unwanted columns and set features/target
X = df.drop(columns=["salary", "salary_currency", "salary_in_usd"])
y = df["salary_in_usd"]

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# List of categorical columns
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

# Preprocessing step
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ],
    remainder="passthrough"  # numerical columns will pass through as-is
)

# Create the model pipeline
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(n_estimators=10, random_state=42))  # Reduced for faster training
])

# Train the model
model.fit(X_train, y_train)

# Save/export the trained model
joblib.dump(model, "salary_model.pkl")
print("✅ Model trained and saved as salary_model.pkl")
