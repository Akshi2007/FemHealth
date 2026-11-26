# FemHealth - Python part (MAT1002)

Setup:   pip install -r requirements.txt
Figures: python plots.py        (saves femhealth_figures.png for your report)
API:     python app.py          (http://localhost:5000)

Endpoints
  POST /api/predict-cycle  {"lengths":[28,30,27,29,31],"n":3}   M5 difference equation + Z-transform
  GET  /api/hormones                                            M3 coupled ODE system, eigenvalues, stability
  POST /api/dose           {"dose_mg":400,"k":0.35,"times":[0,8,16]}   M1 decay + M2 Laplace/Dirac delta
  POST /api/pcos           {"answers":[1,0,2,1,0,1]}

Calling from the website (JS):
  const r = await fetch("http://localhost:5000/api/predict-cycle", {
    method:"POST", headers:{"Content-Type":"application/json"},
    body: JSON.stringify({lengths:[28,30,27,29,31], n:3})});
  const data = await r.json();
