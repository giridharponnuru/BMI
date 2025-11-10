from flask import Flask, render_template, request, redirect, url_for, session
import pandas as pd
import matplotlib.pyplot as plt
import os
from werkzeug.utils import secure_filename

# ------------------ Flask setup ------------------
app = Flask(__name__)
app.secret_key = "supersecret"

UPLOAD_FOLDER = "uploads"
STATIC_FOLDER = "static"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Simple login credentials
USER = {"username": "admin", "password": "1234"}

# ------------------ Utility functions ------------------

def read_any_table(filepath: str, filename: str) -> pd.DataFrame:
    """
    Universal reader for CSV or Excel.
    Handles mis-named files and weird delimiters.
    """
    try:
        # If Excel
        if filename.lower().endswith((".xls", ".xlsx")):
            df = pd.read_excel(filepath, engine="openpyxl")
        else:
            # Try CSV with autodetect
            try:
                df = pd.read_csv(filepath, sep=None, engine="python", quoting=3, on_bad_lines='skip')
            except Exception:
                # Force open as Excel if CSV fails
                df = pd.read_excel(filepath, engine="openpyxl")
    except Exception as e:
        raise ValueError(f"Unable to read file: {e}")

    return df


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detects and normalizes gender, height, and weight columns automatically.
    Works even if columns are named differently (e.g., Stature, Weightkg, etc.)
    """
    rename_map = {}
    for c in df.columns:
        rename_map[c] = c.strip().lower().replace(" ", "_")
    df = df.rename(columns=rename_map)

    # Gender
    gender_candidates = ["gender", "sex", "g", "mf"]
    gender_col = next((c for c in df.columns if c in gender_candidates), None)

    # Height (meters or cm)
    height_candidates = ["height", "height_m", "height_in_m", "height_cm", "stature", "ht"]
    height_col = next((c for c in df.columns if c in height_candidates), None)

    # Weight (kg or grams)
    weight_candidates = ["weight", "weight_kg", "wt", "mass", "body_weight"]
    weight_col = next((c for c in df.columns if c in weight_candidates), None)

    out = df.copy()

    # Normalize height
    if height_col:
        out[height_col] = pd.to_numeric(out[height_col], errors="coerce")
        if out[height_col].dropna().median() > 3:
            out["height_m"] = out[height_col] / 100.0  # cm → m
        else:
            out["height_m"] = out[height_col]
    else:
        out["height_m"] = pd.NA

    # Normalize weight
    if weight_col:
        out[weight_col] = pd.to_numeric(out[weight_col], errors="coerce")
        if out[weight_col].dropna().median() > 250:  # grams → kg
            out["weight_kg"] = out[weight_col] / 1000.0
        else:
            out["weight_kg"] = out[weight_col]
    else:
        out["weight_kg"] = pd.NA

    # Normalize gender
    if gender_col:
        out["gender"] = out[gender_col].astype(str).str.strip().str.lower().replace({
            "m": "male", "male": "male", "man": "male", "1": "male",
            "f": "female", "female": "female", "woman": "female", "0": "female"
        })
    else:
        out["gender"] = pd.NA

    return out


def ensure_gender_column(df: pd.DataFrame, filename: str) -> pd.DataFrame:
    """
    If 'gender' is missing, infer from filename containing 'male'/'female'.
    """
    if "gender" in df.columns and df["gender"].notna().any():
        return df

    f = filename.lower()
    inferred = None
    if "male" in f:
        inferred = "male"
    elif "female" in f:
        inferred = "female"

    if inferred is None:
        raise ValueError("Dataset must include a 'Gender' column or filename must contain 'male' or 'female'.")

    df = df.copy()
    df["gender"] = inferred
    return df


def compute_bmi(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["height_m"] = pd.to_numeric(out["height_m"], errors="coerce")
    out["weight_kg"] = pd.to_numeric(out["weight_kg"], errors="coerce")

    out["bmi"] = pd.NA
    valid = out["height_m"].notna() & out["weight_kg"].notna() & (out["height_m"] > 0)
    out.loc[valid, "bmi"] = out.loc[valid, "weight_kg"] / (out.loc[valid, "height_m"] ** 2)
    out["bmi"] = pd.to_numeric(out["bmi"], errors="coerce")

    # Drop impossible BMI values
    out.loc[(out["bmi"] < 10) | (out["bmi"] > 60), "bmi"] = pd.NA
    return out


def make_plots(df: pd.DataFrame, static_dir: str) -> dict:
    """
    Create and save all charts.
    """
    paths = {}

    # 1) Gender ratio
    gender_counts = df["gender"].value_counts(dropna=False)
    plt.figure(figsize=(4, 4))
    gender_counts.plot(kind="pie", autopct="%1.1f%%", colors=["lightgreen", "darkgreen"])
    plt.title("Male vs Female Ratio")
    plt.ylabel("")
    plt.tight_layout()
    p = os.path.join(static_dir, "gender_ratio.png")
    plt.savefig(p)
    plt.close()
    paths["gender_ratio"] = p

    # 2) BMI distribution (histogram)
    plt.figure(figsize=(5, 4))
    bmi_values = df["bmi"].dropna().astype(float)
    if not bmi_values.empty:
        plt.hist(bmi_values, bins=20, color='lightgreen', edgecolor='black')
        plt.xlabel("BMI")
        plt.ylabel("Frequency")
        plt.title("BMI Distribution (All)")
    else:
        plt.text(0.5, 0.5, "No BMI data available", ha="center", va="center")
    plt.tight_layout()
    p = os.path.join(static_dir, "bmi_hist.png")
    plt.savefig(p)
    plt.close()
    paths["bmi_hist"] = p

    # 3) Average BMI by gender (bar)
    plt.figure(figsize=(5, 4))
    avg_bmi = df.dropna(subset=["bmi"]).groupby("gender")["bmi"].mean().reindex(["male", "female"])
    avg_bmi.plot(kind="bar", color=["lightgreen", "darkgreen"], edgecolor="black")
    plt.ylabel("Average BMI")
    plt.title("Average BMI by Gender")
    plt.xticks(rotation=0)
    plt.tight_layout()
    p = os.path.join(static_dir, "bmi_avg_bar.png")
    plt.savefig(p)
    plt.close()
    paths["bmi_avg_bar"] = p

    # 4) Height vs Weight scatter
    plt.figure(figsize=(5, 4))
    for g, sub in df.dropna(subset=["height_m", "weight_kg"]).groupby("gender"):
        plt.scatter(sub["height_m"], sub["weight_kg"], label=str(g).title())
    plt.xlabel("Height (m)")
    plt.ylabel("Weight (kg)")
    plt.title("Height vs Weight by Gender")
    plt.legend()
    plt.tight_layout()
    p = os.path.join(static_dir, "height_weight_scatter.png")
    plt.savefig(p)
    plt.close()
    paths["height_weight_scatter"] = p

    return paths


# ------------------ Flask Routes ------------------

@app.route("/")
def home():
    return redirect("/login")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        if (request.form.get("username") == USER["username"] and
            request.form.get("password") == USER["password"]):
            session["user"] = USER["username"]
            return redirect("/upload")
        return render_template("login.html", error="Invalid credentials")
    return render_template("login.html")

@app.route("/upload", methods=["GET", "POST"])
def upload():
    if "user" not in session:
        return redirect("/login")

    if request.method == "POST":
        up = request.files.get("file")
        if not up or up.filename.strip() == "":
            return "No file uploaded!"

        filename = secure_filename(up.filename)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        up.save(filepath)

        try:
            df = read_any_table(filepath, filename)
            df = normalize_columns(df)
            df = ensure_gender_column(df, filename)
            df = compute_bmi(df)

            male = int((df["gender"] == "male").sum())
            female = int((df["gender"] == "female").sum())
            avg_bmi_all = round(df["bmi"].dropna().astype(float).mean(), 2) if df["bmi"].notna().any() else "NA"
            avg_bmi_m = round(df.loc[df["gender"]=="male", "bmi"].dropna().astype(float).mean(), 2) if (df["gender"]=="male").any() else "NA"
            avg_bmi_f = round(df.loc[df["gender"]=="female", "bmi"].dropna().astype(float).mean(), 2) if (df["gender"]=="female").any() else "NA"

            paths = make_plots(df, STATIC_FOLDER)

        except Exception as e:
            return f"Error processing file: {e}"

        return render_template(
            "result.html",
            male=male,
            female=female,
            avg_bmi_all=avg_bmi_all,
            avg_bmi_m=avg_bmi_m,
            avg_bmi_f=avg_bmi_f,
            img_ratio=paths["gender_ratio"],
            img_bmi_hist=paths["bmi_hist"],
            img_bmi_bar=paths["bmi_avg_bar"],
            img_scatter=paths["height_weight_scatter"]
        )

    return render_template("upload.html")

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")

if __name__ == "__main__":
    app.run(debug=True)
