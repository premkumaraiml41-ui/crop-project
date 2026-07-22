from flask import Flask, render_template, request
import sqlite3
import os

from services.prediction_service import predict_image

app = Flask(__name__)

app.secret_key = "CropProject@123"

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():

    if request.method == "POST":

        conn = sqlite3.connect("signup.db")
        cursor = conn.cursor()

        cursor.execute(
            "INSERT INTO users(name,username,email,phone,password) VALUES(?,?,?,?,?)",
            (
                request.form["name"],
                request.form["username"],
                request.form["email"],
                request.form["phone"],
                request.form["password"]
            )
        )

        conn.commit()
        conn.close()

        return render_template(
            "signup.html",
            success="Signup Successful and Saved into Database!"
        )

    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        conn = sqlite3.connect("signup.db")
        cursor = conn.cursor()

        cursor.execute(
            "SELECT * FROM users WHERE username=? AND password=?",
            (
                request.form["username"],
                request.form["password"]
            )
        )

        user = cursor.fetchone()

        conn.close()

        if user:
            return render_template("userpage.html")

        return render_template(
           "login.html",
           error="❌ Invalid Username or Password"
        )

    return render_template("login.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():

    if request.method == "GET":
        return render_template("predict.html")

    image = request.files["image"]

    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        image.filename
    )

    image.save(filepath)

    try:
        crop, confidence = predict_image(filepath)
    except (FileNotFoundError, RuntimeError) as error:
        return render_template("predict.html", error=str(error)), 503

    suggestions = {

        "AnnualCrop": "Healthy crop detected. Continue irrigation and balanced fertilizer.",

        "Forest": "Healthy vegetation detected. No immediate action required.",

        "HerbaceousVegetation": "Monitor weeds and maintain soil moisture.",

        "Highway": "Non-agricultural land detected.",

        "Industrial": "Industrial area detected.",

        "Pasture": "Maintain grazing conditions and monitor grass growth.",

        "PermanentCrop": "Inspect leaves regularly and maintain irrigation.",

        "Residential": "Residential region detected.",

        "River": "Water body detected.",

        "SeaLake": "Water body detected."

    }

    suggestion = suggestions.get(
        crop,
        "No suggestion available."
    )

    return render_template(
        "result.html",
        crop=crop,
        confidence=round(confidence, 2),
        suggestion=suggestion
    )


@app.route("/admin", methods=["GET", "POST"])
def admin():

    if request.method == "POST":

        username = request.form["username"]
        password = request.form["password"]

        if username == "admin" and password == "admin123":

            return render_template("admin_page.html")

        return render_template(
           "admin_login.html",
           error="❌ Invalid Admin Username or Password"
        )

    return render_template("admin_login.html")

@app.route("/view_users")
def view_users():

    conn = sqlite3.connect("signup.db")

    cursor = conn.cursor()

    cursor.execute("SELECT * FROM users")

    users = cursor.fetchall()

    conn.close()

    return render_template(
        "view_users.html",
        users=users
    )


if __name__ == "__main__":
    app.run(debug=True)
