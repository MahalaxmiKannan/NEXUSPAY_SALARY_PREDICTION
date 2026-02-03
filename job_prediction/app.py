# app.py
from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib

app = Flask(__name__)
model = joblib.load("salary_model.pkl")
df = pd.read_csv("salaries.csv")

@app.route("/")
def home():
    return render_template("index.html")

def generate_suggestions(data):
    tips = []
    exp = data["experience_level"].upper()
    job = data["job_title"].lower()
    remote = int(data["remote_ratio"])
    size = data["company_size"].upper()
    residence = data["employee_residence"].upper()
    company_loc = data["company_location"].upper()

    if exp in ["EN", "MI"]:
        tips.append("📈 Level up to Senior or Expert level to boost your salary.")
    if "analyst" in job or "assistant" in job:
        tips.append("💼 Consider transitioning to roles like Data Scientist or ML Engineer.")
    if remote < 50:
        tips.append("🌐 Try applying for hybrid/remote jobs—they tend to offer higher pay.")
    if size in ["S", "M"]:
        tips.append("🏢 Large companies generally offer better pay and perks.")
    if residence not in ["US", "UK", "DE", "CA"]:
        tips.append("🌍 Explore remote jobs in international companies to increase your earnings.")
    if company_loc not in ["US", "UK", "DE", "CA"]:
        tips.append("🗺️ Working for companies based in high-paying countries can significantly raise your salary.")

    return tips

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        df_input = pd.DataFrame([data])
        df_input["work_year"] = df_input["work_year"].astype(int)
        df_input["remote_ratio"] = df_input["remote_ratio"].astype(int)

        prediction = model.predict(df_input)[0]
        suggestions = generate_suggestions(data)

        return jsonify({
            "predicted_salary": round(prediction, 2),
            "tips": suggestions
        })
    except Exception as e:
        return jsonify({"error": str(e)})

@app.route("/distribution", methods=["GET"])
def get_distribution():
    salaries = df["salary_in_usd"].dropna()
    bins = pd.cut(salaries, bins=10).value_counts().sort_index()
    labels = [f"${int(i.left)} - ${int(i.right)}" for i in bins.index]
    counts = bins.tolist()
    return jsonify({"labels": labels, "counts": counts})

@app.route("/autocomplete", methods=["GET"])
def get_autocomplete():
    jobs = df["job_title"].dropna().unique().tolist()
    countries = df["employee_residence"].dropna().unique().tolist()
    return jsonify({"job_titles": jobs, "locations": countries})

if __name__ == "__main__":
    app.run(debug=True)
