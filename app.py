from flask import Flask, render_template, request, redirect, url_for, flash
from src.predict_pipeline import PredictPipeline

from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from flask_bcrypt import Bcrypt


app = Flask(__name__)

# ---------------- CONFIG ---------------- #

app.config['SECRET_KEY'] = 'secret123'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'

db = SQLAlchemy(app)
bcrypt = Bcrypt(app)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"


# ---------------- USER MODEL ---------------- #

class User(db.Model, UserMixin):

    id = db.Column(db.Integer, primary_key=True)

    username = db.Column(db.String(100), unique=True, nullable=False)

    email = db.Column(db.String(120), unique=True, nullable=False)

    password = db.Column(db.String(200), nullable=False)


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


# ---------------- HOME PAGE ---------------- #

@app.route('/')
@login_required
def home():
    return render_template("index.html")


# ---------------- PREDICTION ---------------- #

@app.route('/predict', methods=['POST'])
@login_required
def predict():

    features = {
        "GrLivArea": float(request.form["GrLivArea"]),
        "LotArea": float(request.form["LotArea"]),
        "TotRmsAbvGrd": float(request.form["TotRmsAbvGrd"]),
        "FullBath": float(request.form["FullBath"]),
        "GarageCars": float(request.form["GarageCars"]),
        "OverallQual": float(request.form["OverallQual"]),
        "YearBuilt": float(request.form["YearBuilt"]),
        "TotalBsmtSF": float(request.form["TotalBsmtSF"])
    }

    pipeline = PredictPipeline()

    prediction = pipeline.predict(features)

    return render_template(
        "index.html",
        prediction_text=f"Predicted House Price: ${round(prediction,2)}"
    )


# ---------------- REGISTER ---------------- #

@app.route('/register', methods=['GET', 'POST'])
def register():

    if request.method == "POST":

        username = request.form["username"]
        email = request.form["email"]
        password = request.form["password"]

        hashed_password = bcrypt.generate_password_hash(password).decode('utf-8')

        new_user = User(
            username=username,
            email=email,
            password=hashed_password
        )

        db.session.add(new_user)
        db.session.commit()

        flash("Account created successfully. Please login.")

        return redirect(url_for("login"))

    return render_template("register.html")


# ---------------- LOGIN ---------------- #

@app.route('/login', methods=['GET', 'POST'])
def login():

    if request.method == "POST":

        email = request.form["email"]
        password = request.form["password"]

        user = User.query.filter_by(email=email).first()

        if user and bcrypt.check_password_hash(user.password, password):

            login_user(user)

            return redirect(url_for("home"))

        else:
            flash("Invalid email or password")

    return render_template("login.html")


# ---------------- LOGOUT ---------------- #

@app.route('/logout')
@login_required
def logout():

    logout_user()

    return redirect(url_for("login"))


# ---------------- MAIN ---------------- #

if __name__ == "__main__":

    with app.app_context():
        db.create_all()

    app.run(debug=True)