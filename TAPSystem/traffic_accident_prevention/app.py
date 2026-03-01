from flask import Flask, request, jsonify, render_template, redirect, session
from flask_cors import CORS
import joblib
import pandas as pd
import os
import sqlite3
from datetime import datetime

# ===============================
# DATABASE INITIALIZATION
# ===============================
def init_db():
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            email TEXT UNIQUE,
            password TEXT,
            role TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ===============================
# FLASK APP SETUP
# ===============================
app = Flask(__name__)
app.secret_key = "supersecretkey"
CORS(app)

BASE_PATH = r"C:\Users\V Tejaswi\Desktop\TAPSystem\traffic_accident_prevention"

# ===============================
# LOAD MODEL & ENCODERS
# ===============================
model = joblib.load(os.path.join(BASE_PATH, "xgboost_accident_model.pkl"))
weather_encoder = joblib.load(os.path.join(BASE_PATH, "weather_encoder.pkl"))
traffic_encoder = joblib.load(os.path.join(BASE_PATH, "traffic_encoder.pkl"))
road_encoder = joblib.load(os.path.join(BASE_PATH, "road_encoder.pkl"))

severity_map = {
    0: "Minor",
    1: "Serious",
    2: "Fatal"
}

# ===============================
# LOAD HOTSPOTS (DBSCAN OUTPUT)
# ===============================
HOTSPOTS = []
hotspot_file = os.path.join(BASE_PATH, "hotspots_dbscan.csv")
if os.path.exists(hotspot_file):
    hotspots_df = pd.read_csv(hotspot_file)
    HOTSPOTS = hotspots_df.to_dict(orient="records")

# ===============================
# AUTH ROUTES
# ===============================
@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        try:
            conn = sqlite3.connect("users.db")
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO users (name, email, password, role) VALUES (?, ?, ?, ?)",
                (
                    request.form["name"],
                    request.form["email"],
                    request.form["password"],
                    request.form["role"]
                )
            )
            conn.commit()
            conn.close()
            return redirect("/login")
        except:
            return "❌ Email already registered"
    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        conn = sqlite3.connect("users.db")
        cursor = conn.cursor()
        cursor.execute(
            "SELECT name, role FROM users WHERE email=? AND password=?",
            (request.form["email"], request.form["password"])
        )
        user = cursor.fetchone()
        conn.close()

        if user:
            session["user"] = user[0]
            session["role"] = user[1]
            return redirect("/admin" if user[1] == "admin" else "/")
        else:
            return "❌ Invalid credentials"

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")

# ===============================
# USER HOME
# ===============================
@app.route("/")
def home():
    if "user" not in session:
        return redirect("/login")
    return render_template("index.html", user=session["user"])

@app.route("/admin")
def admin_dashboard():
    if session.get("role") != "admin":
        return "⛔ Access Denied", 403
    return render_template("admin_dashboard.html", user=session["user"])

@app.route("/auto-fill", methods=["POST"])
def auto_fill():
    if "user" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    data = request.json
    latitude = float(data["latitude"])
    longitude = float(data["longitude"])

    now = datetime.now()
    hour = now.hour
    day = now.day
    month = now.month
    day_of_week = now.weekday()

    if month in [11, 12, 1]:
        weather = "Foggy"
    elif month in [6, 7, 8]:
        weather = "Rainy"
    elif month in [2, 3, 9, 10]:
        weather = "Cloudy"
    else:
        weather = "Clear"

    traffic_density = "High" if (7 <= hour <= 10 or 17 <= hour <= 20) else "Medium"

    if latitude > 18.4:
        road_type = "Highway"
    elif latitude > 17.7:
        road_type = "Residential"
    else:
        road_type = "Urban"

    return jsonify({
        "latitude": latitude,
        "longitude": longitude,
        "hour": hour,
        "day": day,
        "month": month,
        "day_of_week": day_of_week,
        "weather": weather,
        "traffic_density": traffic_density,
        "road_type": road_type
    })

# ===============================
# PREDICTION API
# ===============================
@app.route("/predict", methods=["POST"])
def predict():
    if "user" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    data = request.get_json()

    try:
        features = pd.DataFrame([{
            "latitude": float(data["latitude"]),
            "longitude": float(data["longitude"]),
            "hour": int(data["hour"]),
            "day": int(data["day"]),
            "month": int(data["month"]),
            "day_of_week": int(data["day_of_week"]),
            "weather": weather_encoder.transform([data["weather"]])[0],
            "traffic_density": traffic_encoder.transform([data["traffic_density"]])[0],
            "road_type": road_encoder.transform([data["road_type"]])[0]
        }])

        prediction = int(model.predict(features)[0])
        probabilities = model.predict_proba(features)[0]

        return jsonify({
            "prediction_class": prediction,
            "severity": severity_map[prediction],
            "confidence": round(float(probabilities[prediction]), 3),
            "probabilities": {
                "Minor": round(float(probabilities[0]), 3),
                "Serious": round(float(probabilities[1]), 3),
                "Fatal": round(float(probabilities[2]), 3)
            }
        })

    except Exception as e:
        return jsonify({
            "severity": "Error",
            "confidence": 0,
            "error": str(e)
        }), 400

# ===============================
# HOTSPOTS PAGES
# ===============================
@app.route("/hotspots")
def hotspots_page():
    if "user" not in session:
        return redirect("/login")
    return render_template("hotspots.html", user=session["user"])


@app.route("/admin/hotspots")
def admin_hotspots():
    if session.get("role") != "admin":
        return "⛔ Access Denied", 403
    return render_template("hotspots.html", user=session["user"])

# ===============================
# HOTSPOTS API (FOR MAP)
# ===============================
@app.route("/api/hotspots")
def get_hotspots():
    if "user" not in session:
        return jsonify([])

    return jsonify([
        {
            "latitude": float(h["latitude"]),
            "longitude": float(h["longitude"]),
            "risk_score": float(h.get("risk_score", 0)),
            "accident_count": int(h.get("accident_count", 0))
        }
        for h in HOTSPOTS
    ])

# ===============================
# RUN SERVER
# ===============================
if __name__ == "__main__":
    app.run(debug=True)
