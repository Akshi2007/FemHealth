"""Generate report figures for the assignment:  python plots.py  -> saves PNGs"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import models as m

lengths = [28, 30, 27, 29, 31, 28, 29, 30]
p = m.predict_next_cycles(lengths, 4)
h = m.hormone_system()
dose = m.drug_concentration(400, 0.35, [0, 8, 16], 36)

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(range(1, len(lengths) + 1), lengths, "o-", label="observed")
ax[0].plot(range(len(lengths) + 1, len(lengths) + 5), p["predictions"], "s--", label="difference eq.")
ax[0].axhline(p["equilibrium"], ls=":", c="gray", label=f"equilibrium {p['equilibrium']:.1f}")
ax[0].set(title="M5: L[n+1]=aL[n]+b", xlabel="cycle n", ylabel="days"); ax[0].legend()
ax[1].plot(h["t"], h["estrogen"], label="Estrogen"); ax[1].plot(h["t"], h["progesterone"], label="Progesterone")
ax[1].set(title="M3: coupled ODE system", xlabel="day"); ax[1].legend()
ax[2].plot(dose["t"], dose["C"]); ax[2].set(title="M1/M2: decay with repeated doses", xlabel="hour", ylabel="C")
plt.tight_layout(); plt.savefig("femhealth_figures.png", dpi=150)
print(p); print({k: h[k] for k in ("matrix", "eigenvalues", "stable")})
