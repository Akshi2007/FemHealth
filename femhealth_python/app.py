"""FemHealth Python backend.   Run:  pip install flask flask-cors numpy scipy sympy   then   python app.py"""
from flask import Flask, jsonify, request, render_template
try:
    from flask_cors import CORS
except ImportError:  # run without CORS if flask-cors is not installed
    CORS = None
import models as m

app = Flask(__name__)
@app.route("/")
def home():
    return render_template("index.html")
if CORS:
    CORS(app)  # lets the HTML page (opened from file or another port) call this API


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/predict-cycle")          # M5 difference equation
def predict_cycle():
    d = request.get_json(force=True)
    try:
        r = m.predict_next_cycles(d["lengths"], int(d.get("n", 3)))
        r["z_transform"] = m.z_transform_note(r["a"], r["b"])
        return jsonify(r)
    except (KeyError, ValueError) as e:
        return jsonify(error=str(e)), 400


@app.get("/api/hormones")                # M3 system of ODEs
def hormones():
    return jsonify(m.hormone_system())


@app.post("/api/dose")                   # M1 + M2 decay with doses
def dose():
    d = request.get_json(force=True)
    r = m.drug_concentration(d.get("dose_mg", 400), d.get("k", 0.35), d.get("times", [0, 8, 16]), d.get("hours", 48))
    r["laplace"] = m.laplace_dose_solution(d.get("k", 0.35))
    return jsonify(r)


@app.post("/api/pcos")
def pcos():
    a = request.get_json(force=True).get("answers", [])
    if len(a) != 6 or any(x not in (0, 1, 2) for x in a):
        return jsonify(error="answers must be 6 values from 0,1,2"), 400
    return jsonify(m.pcos_screen(a))


if __name__ == "__main__":
    app.run(debug=True, port=5000)
