"""Step 4 - Figures (2D and 3D) for the paper. Output: figures/fig_XX_*.png"""
import os, pickle, warnings, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d import Axes3D  # noqa
from scipy import stats, optimize
from statsmodels.regression.quantile_regression import QuantReg
import statsmodels.api as sm

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
exec(open(os.path.join(ROOT, "code", "03_estimate.py")).read().split("# ------------------------------------------------------------------ main")[0])
R = pickle.load(open(os.path.join(ROOT, "output", "results.pkl"), "rb"))

# ---------------------------------------------------------------- style (reference palette, fixed order)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRIDC = "#0b0b0b", "#52514e", "#e4e3df"
SEQ = LinearSegmentedColormap.from_list("seqblue", ["#e8f1fc", "#9cc3f0", "#2a78d6", "#123e73"])
DIV = LinearSegmentedColormap.from_list("div", ["#b53a1c", "#eb6834", "#f2c7b5", "#efefed", "#b8d3f3", "#2a78d6", "#123e73"])
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.edgecolor": "#bdbcb6", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 220,
    "savefig.bbox": "tight", "lines.linewidth": 2})
CAPTIONS = {}


def save(fig, name, caption):
    fig.savefig(os.path.join(FIG, name + ".png"), facecolor="white")
    plt.close(fig)
    CAPTIONS[name] = caption
    print("fig", name, flush=True)


def style3d(ax):
    ax.zaxis.labelpad = max(ax.zaxis.labelpad, 9)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor((0.97, 0.97, 0.96, 1)); a.pane.set_edgecolor("#d6d5d0")
        a._axinfo["grid"]["color"] = GRIDC; a._axinfo["grid"]["linewidth"] = 0.5
    ax.tick_params(labelsize=8, colors=INK2)


# ---------------------------------------------------------------- data used in estimation
Y = "growth_lead_w"
yd = pd.get_dummies(df.year, prefix="yr", drop_first=True, dtype=float)
D = pd.concat([df, yd], axis=1)
YD = R["YD"]
XI = BASE + INTER + CTRL + YD
XB = BASE + CTRL + YD
S = sample(D, Y, XI + ["region"]).reset_index(drop=True)
xbar = S[XI].mean()
AI_MU, AI_SD = df["AIRI"].mean(), df["AIRI"].std()
G = R["grid"]; GT = np.array(G["taus"])
I = {x: i for i, x in enumerate(G["X"])}
INC_COL = {"High income": C[0], "Upper middle income": C[2], "Lower middle income": C[1], "Low income": C[6]}
REG_ORDER = S.groupby("region").AIRI.mean().sort_values(ascending=False).index.tolist()


def beta_at(res, tau_idx):
    return res["beta"][tau_idx]


def intercept(res, j):
    a, d = res["fe_mean"]
    return a + d * res["q"][j]


def predict(res, j, **over):
    """Conditional quantile j for a profile at sample means, overriding AI/risks (AI in s.d. units)."""
    x = xbar.copy()
    for k, v in over.items():
        x[k] = v
    x["AIxPOL"], x["AIxFIN"], x["AIxGEO"] = x["AI"] * x["POL"], x["AI"] * x["FIN"], x["AI"] * x["GEO"]
    xv = x[res["X"]].values
    return intercept(res, j) + xv @ res["beta"][j]


def predict_grid(res, j, var, avals, rvals):
    Z = np.zeros((len(rvals), len(avals)))
    for r_i, rv in enumerate(rvals):
        for a_i, av in enumerate(avals):
            Z[r_i, a_i] = predict(res, j, AI=av, **{var: rv})
    return Z


def to_airi(sd):
    return AI_MU + sd * AI_SD


j05 = int(np.argmin(np.abs(GT - 0.05)))
avals = np.linspace(-1.8, 2.0, 40)
rvals = np.linspace(-2.0, 2.0, 40)

# ============================================================ F1 conceptual framework
fig, ax = plt.subplots(figsize=(9.5, 4.8)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(-0.2, 5)
def box(x, y, w, h, t, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9.2, color=INK)
box(0.2, 0.1, 2.6, 1.1, "AI readiness\n(digital infrastructure, skills,\ninnovation, regulation)", "#e8f1fc", C[0])
box(3.7, 3.85, 2.6, 0.9, "Political risk\n(instability, corruption, voice)", "#fdebe3", C[1])
box(3.7, 2.65, 2.6, 0.9, "Financial risk\n(inflation, CA, reserves, credit)", "#fdebe3", C[1])
box(3.7, 1.45, 2.6, 0.9, "Geopolitical risk\n(GPR exposure)", "#fdebe3", C[1])
box(7.3, 2.35, 2.5, 1.2, "Conditional distribution\nof GDP growth (t+1)\nGrowth-at-Risk = Q(0.05)", "#e3f6ee", C[2])
ax.annotate("", (8.55, 2.3), (2.85, 0.65), arrowprops=dict(arrowstyle="-|>", color=C[0], lw=2.4,
            connectionstyle="angle,angleA=0,angleB=90,rad=8"))
ax.text(6.9, 0.35, "H1: AI readiness lifts the lower tail", fontsize=8.8, color=C[0], ha="center")
for yy in (4.3, 3.1, 1.9):
    ax.annotate("", (7.25, 2.95), (6.35, yy), arrowprops=dict(arrowstyle="-|>", color=C[1], lw=1.5))
ax.annotate("", (5.0, 0.72), (5.0, 1.4), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.3, ls="--"))
ax.text(5.15, 1.0, "H2-H4: risk moderates the AI effect (AI x risk)", fontsize=8.3, color=INK2)
save(fig, "fig01_framework", "Conceptual framework. AI readiness affects the full conditional distribution of next-year growth; political, financial and geopolitical risk shift the distribution directly and moderate the AI effect (interaction terms).")

# ============================================================ F2 AIRI trajectories by region
fig, ax = plt.subplots(figsize=(8.5, 4.4))
m = df.groupby(["region", "year"]).AIRI.mean().unstack(0)
for k, rg in enumerate(REG_ORDER):
    ax.plot(m.index, m[rg], color=C[k], marker="o", ms=4.5, label=rg)
ax.set_ylabel("AI Readiness Index (0-100)"); ax.set_xlabel("")
ax.set_title("AI readiness rose everywhere, but regional gaps persisted", loc="left")
ax.legend(ncol=2, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.08))
save(fig, "fig02_airi_regions", "Average AI Readiness Index (AIRI, 0-100) by World Bank region, 2017-2024 (150 economies).")

# ============================================================ F3 AIRI pillars heatmap + validation
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.3), gridspec_kw={"width_ratios": [1, 1.1]})
pc = [c for c in df.columns if c.startswith("P_")]
cm = df[pc + ["AIRI"]].corr()
lab = [c[2:] for c in pc] + ["AIRI"]
im = axs[0].imshow(cm.values, cmap=SEQ, vmin=0, vmax=1)
axs[0].set_xticks(range(len(lab)), lab, rotation=40, ha="right", fontsize=8); axs[0].set_yticks(range(len(lab)), lab, fontsize=8)
for i in range(len(lab)):
    for j in range(len(lab)):
        axs[0].text(j, i, f"{cm.values[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if cm.values[i, j] > 0.6 else INK)
axs[0].grid(False); axs[0].set_title("(a) Pillar correlations", loc="left")
d23 = df[df.year == 2023]
for k, inc in enumerate(INC_COL):
    s = d23[d23.income == inc]
    axs[1].scatter(s.ln_gdppc, s.AIRI, s=26, color=INC_COL[inc], edgecolor="white", lw=0.6, label=inc)
r = d23[["ln_gdppc", "AIRI"]].corr().iloc[0, 1]
axs[1].set_xlabel("ln GDP per capita (PPP, const. 2021 $)"); axs[1].set_ylabel("AIRI (2023)")
axs[1].set_title(f"(b) AIRI vs. income, 2023 (r = {r:.2f})", loc="left"); axs[1].legend(fontsize=8)
save(fig, "fig03_airi_construction", "Construction and validation of the AI Readiness Index: (a) correlations among the four pillars and the composite; (b) the composite against log GDP per capita in 2023.")

# ============================================================ F4 growth distribution by year
fig, ax = plt.subplots(figsize=(9, 4.3))
yrs = sorted(df.year.unique()); data = [df[df.year == y].gdp_growth.dropna().clip(-25, 25) for y in yrs]
vp = ax.violinplot(data, positions=yrs, showextrema=False, widths=0.8)
for b in vp["bodies"]:
    b.set_facecolor("#9cc3f0"); b.set_edgecolor(C[0]); b.set_alpha(0.8)
q05 = [np.percentile(x, 5) for x in data]; q50 = [np.median(x) for x in data]
ax.plot(yrs, q50, color=C[0], marker="o", label="Median"); ax.plot(yrs, q05, color=C[1], marker="o", label="5th percentile (cross-country)")
ax.axhline(0, color=INK2, lw=0.8)
ax.set_ylabel("Real GDP growth, % (clipped at +/-25)"); ax.legend(loc="lower right")
ax.set_title("The lower tail moves much more than the median", loc="left")
save(fig, "fig04_growth_distribution", "Cross-country distribution of real GDP growth by year, 2017-2024, with the median and 5th percentile.")

# ============================================================ F5 3D density surface of growth by year
from scipy.stats import gaussian_kde
gx = np.linspace(-15, 15, 160)
Zd = np.array([gaussian_kde(df[df.year == y].gdp_growth.dropna().clip(-30, 30), bw_method=0.35)(gx) for y in yrs])
fig = plt.figure(figsize=(9, 6)); ax = fig.add_subplot(111, projection="3d")
XX, YY = np.meshgrid(gx, yrs)
ax.plot_surface(XX, YY, Zd, cmap=SEQ, rstride=1, cstride=2, linewidth=0.2, edgecolor="#ffffff55", antialiased=True)
for k, y in enumerate(yrs):
    ax.plot(gx, np.full_like(gx, y), Zd[k], color=C[1] if y == 2020 else INK2, lw=1.6 if y == 2020 else 0.6)
ax.set_xlabel("GDP growth (%)"); ax.set_ylabel("Year"); ax.set_zlabel("Density"); ax.view_init(28, -58); style3d(ax)
ax.set_title("Density of growth across 150 economies, 2017-2024 (2020 in orange)")
save(fig, "fig05_3d_density_by_year", "Three-dimensional kernel density surface of real GDP growth by year. The 2020 slice (orange) shows the left-tail shift that motivates a Growth-at-Risk approach.")

# ============================================================ F6 scatter AI vs growth with QR lines
fig, ax = plt.subplots(figsize=(8, 4.8))
s = df.dropna(subset=["AIRI", "growth_lead"])
ax.scatter(s.AIRI, s.growth_lead.clip(-20, 20), s=9, color="#9cc3f0", edgecolor="none", alpha=0.7, label="Country-years")
xs = np.linspace(s.AIRI.min(), s.AIRI.max(), 50)
for k, (t, col) in enumerate([(0.05, C[1]), (0.5, C[0]), (0.95, C[2])]):
    f = QuantReg(s.growth_lead, sm.add_constant(s.AIRI)).fit(q=t)
    ax.plot(xs, f.params.iloc[0] + f.params.iloc[1] * xs, color=col, label=f"Q({t:.2f}): slope {f.params.iloc[1]:.3f}")
ax.set_xlabel("AI Readiness Index (t)"); ax.set_ylabel("GDP growth, t+1 (%)"); ax.legend(fontsize=8.5)
ax.set_title("Unconditional quantile fits: the 5th percentile line is steepest", loc="left")
save(fig, "fig06_scatter_quantile_lines", "AI readiness and next-year growth with univariate quantile regression lines at the 5th, 50th and 95th percentiles.")

# ============================================================ F7 correlation heatmap
vv = ["growth_lead", "AIRI", "POL", "FIN", "GEO", "growth_lag", "ln_gdppc", "investment", "trade_open", "pop_growth"]
nm = ["Growth t+1", "AIRI", "Political risk", "Financial risk", "Geopol. risk", "Growth t-1", "ln GDPpc", "Investment", "Trade", "Pop. growth"]
cm = S[vv].corr().values
fig, ax = plt.subplots(figsize=(7.2, 6))
im = ax.imshow(cm, cmap=DIV, vmin=-1, vmax=1)
ax.set_xticks(range(len(nm)), nm, rotation=45, ha="right"); ax.set_yticks(range(len(nm)), nm); ax.grid(False)
for i in range(len(nm)):
    for j in range(len(nm)):
        ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if abs(cm[i, j]) > 0.6 else INK)
fig.colorbar(im, ax=ax, shrink=0.75)
ax.set_title("Pairwise correlations, estimation sample", loc="left")
save(fig, "fig07_correlations", "Pairwise correlation matrix of the dependent variable, AI readiness, risk indices and controls (estimation sample).")

# ============================================================ F8 3D scatter
fig = plt.figure(figsize=(8.5, 6.5)); ax = fig.add_subplot(111, projection="3d")
for inc, col in INC_COL.items():
    s = S[S.income == inc]
    ax.scatter(s.AIRI, s.POL, s.growth_lead.clip(-20, 20), color=col, s=12, depthshade=True, label=inc, edgecolor="white", lw=0.3)
ax.set_xlabel("AIRI"); ax.set_ylabel("Political risk (z)"); ax.set_zlabel("Growth t+1 (%)"); ax.view_init(18, -50); style3d(ax)
ax.legend(fontsize=8, loc="upper left"); ax.set_title("AI readiness, political risk and next-year growth")
save(fig, "fig08_3d_scatter", "Three-dimensional scatter of AI readiness, political risk and next-year growth by income group.")

# ============================================================ F9 MMQR coefficient paths (main regressors)
GB = R["grid_base"]; ib = {x: i for i, x in enumerate(GB["X"])}
ols = dict(zip(XB, R["ols_base"][0]))
fig, axs = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True)
for ax, v, col in zip(axs.flat, BASE, [C[0], C[1], C[1], C[1]]):
    k = ib[v]
    ax.fill_between(GT, GB["lo"][:, k], GB["hi"][:, k], color=col, alpha=0.18, lw=0, label="90% bootstrap CI")
    ax.plot(GT, GB["beta"][:, k], color=col, label="MMQR")
    ax.axhline(ols[v], color=INK2, ls="--", lw=1.2, label="OLS")
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_title(LABEL[v], loc="left")
for ax in axs[1]: ax.set_xlabel("Quantile (tau)")
axs[0, 0].legend(fontsize=8)
fig.suptitle("Quantile-varying effects on next-year growth (pp per 1 s.d.)", x=0.06, ha="left", fontweight="bold")
fig.tight_layout()
save(fig, "fig09_coef_paths_main", "MMQR coefficients across quantiles for AI readiness and the three risk indices (baseline model with region and year fixed effects), with 90% country-cluster bootstrap bands and the OLS estimate.")

# ============================================================ F10 interaction coefficient paths
ols_i = dict(zip(XI, R["ols_inter"][0]))
fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
for ax, v, col in zip(axs, INTER, [C[6], C[3], C[7]]):
    k = I[v]
    ax.fill_between(GT, G["lo"][:, k], G["hi"][:, k], color=col, alpha=0.18, lw=0)
    ax.plot(GT, G["beta"][:, k], color=col); ax.axhline(ols_i[v], color=INK2, ls="--", lw=1.2)
    ax.axhline(0, color=INK, lw=0.7); ax.set_title(LABEL[v], loc="left"); ax.set_xlabel("Quantile (tau)")
axs[0].set_ylabel("Coefficient")
fig.tight_layout()
save(fig, "fig10_coef_paths_interactions", "MMQR interaction coefficients across quantiles with 90% bootstrap bands; dashed line is OLS.")

# ============================================================ F11-13 3D surfaces of GaR (Q05) over AI x risk
for num, var, nice in [(11, "POL", "political"), (12, "FIN", "financial"), (13, "GEO", "geopolitical")]:
    Z = predict_grid(G, j05, var, avals, rvals)
    A_, R_ = np.meshgrid(to_airi(avals), rvals)
    fig = plt.figure(figsize=(9, 6.6)); ax = fig.add_subplot(111, projection="3d")
    nrm = TwoSlopeNorm(vmin=min(Z.min(), -0.01), vcenter=0, vmax=max(Z.max(), 0.01))
    surf = ax.plot_surface(A_, R_, Z, cmap=DIV, norm=nrm, rstride=1, cstride=1, linewidth=0.15, edgecolor="#ffffff66")
    ax.contour(A_, R_, Z, levels=10, zdir="z", offset=Z.min() - 1.5, cmap=DIV, norm=nrm, linewidths=1)
    ax.set_zlim(Z.min() - 1.5, Z.max() + 0.5)
    ax.set_xlabel("AI Readiness Index", labelpad=8); ax.set_ylabel(f"{nice.capitalize()} risk (z)", labelpad=8); ax.set_zlabel("GaR: Q(0.05) growth, %", labelpad=10)
    ax.set_box_aspect(None, zoom=0.88)
    ax.view_init(24, -130); style3d(ax); fig.colorbar(surf, ax=ax, shrink=0.55, pad=0.08, label="5th-percentile growth (%)")
    ax.set_title(f"Growth-at-Risk surface: AI readiness x {nice} risk")
    save(fig, f"fig{num}_3d_gar_ai_{var.lower()}",
         f"Predicted Growth-at-Risk (5th conditional percentile of next-year growth) over AI readiness and {nice} risk, other covariates at sample means. Floor: contour projection.")

# ============================================================ F14 3D conditional quantile function tau x AI
Zq = np.array([[predict(G, j, AI=a) for a in avals] for j in range(len(GT))])
A_, T_ = np.meshgrid(to_airi(avals), GT)
fig = plt.figure(figsize=(9, 6.6)); ax = fig.add_subplot(111, projection="3d")
surf = ax.plot_surface(A_, T_, Zq, cmap=SEQ, linewidth=0.15, edgecolor="#ffffff66")
ax.plot(to_airi(avals), np.full_like(avals, GT[j05]), Zq[j05], color=C[1], lw=2.5, label="GaR (tau = 0.05)")
ax.set_xlabel("AI Readiness Index"); ax.set_ylabel("Quantile (tau)"); ax.set_zlabel("Predicted growth t+1 (%)")
ax.view_init(22, -125); style3d(ax); ax.legend(loc="upper left", fontsize=8)
ax.set_title("Conditional quantile function of growth across AI readiness")
save(fig, "fig14_3d_quantile_function", "Conditional quantile surface: predicted next-year growth for every quantile (0.05-0.95) and AI readiness level; the orange line traces Growth-at-Risk. The surface flattens in tau as AI rises, i.e. the distribution narrows from below.")

# ============================================================ F15 3D marginal-effect surfaces tau x risk
def me_surface(var, rv):
    return np.array([[G["beta"][j, I["AI"]] + G["beta"][j, I["AIx" + var]] * r for r in rv] for j in range(len(GT))])
fig = plt.figure(figsize=(13, 5.2))
for k, (var, nice) in enumerate([("POL", "Political"), ("FIN", "Financial"), ("GEO", "Geopolitical")]):
    ax = fig.add_subplot(1, 3, k + 1, projection="3d")
    Zm = me_surface(var, rvals); R_, T_ = np.meshgrid(rvals, GT)
    nrm = TwoSlopeNorm(vmin=min(Zm.min(), -0.01), vcenter=0, vmax=max(Zm.max(), 0.01))
    ax.plot_surface(R_, T_, Zm, cmap=DIV, norm=nrm, linewidth=0.1, edgecolor="#ffffff55")
    ax.set_xlabel(f"{nice} risk (z)", fontsize=8); ax.set_ylabel("tau", fontsize=8); ax.set_zlabel("dQ/dAI", fontsize=8)
    ax.view_init(24, -125); style3d(ax); ax.set_title(f"{nice} risk", fontsize=10)
fig.suptitle("Marginal effect of AI readiness (pp per s.d.) across quantiles and risk levels", fontweight="bold")
save(fig, "fig15_3d_marginal_effects", "Marginal effect of a one-s.d. increase in AI readiness on each conditional quantile of next-year growth, as a function of each risk index (beta_AI(tau) + beta_AIxRisk(tau) x Risk).")

# ============================================================ F16 2D heatmaps of the same
fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
allZ = [me_surface(v, rvals) for v in ["POL", "FIN", "GEO"]]
vmax = max(abs(z).max() for z in allZ)
for ax, Zm, nice in zip(axs, allZ, ["Political", "Financial", "Geopolitical"]):
    im = ax.imshow(Zm, origin="lower", aspect="auto", extent=[rvals[0], rvals[-1], GT[0], GT[-1]], cmap=DIV, vmin=-vmax, vmax=vmax)
    cs = ax.contour(rvals, GT, Zm, levels=[0], colors=INK, linewidths=1.2)
    ax.set_xlabel(f"{nice} risk (z)"); ax.grid(False); ax.set_title(nice + " risk", loc="left")
axs[0].set_ylabel("Quantile (tau)")
fig.colorbar(im, ax=axs, shrink=0.85, label="Marginal effect of AI (pp)")
save(fig, "fig16_heatmap_marginal_effects", "Heat maps of the marginal effect of AI readiness across quantiles and risk levels; the black line marks a zero effect.")

# ============================================================ F17 ME at q05 with bootstrap CI vs risk
RI = R["inter"]; ti = RI["taus"].index(0.05); tm = RI["taus"].index(0.50); ii = {x: i for i, x in enumerate(RI["X"])}
fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.7), sharey=True)
for ax, var, nice in zip(axs, ["POL", "FIN", "GEO"], ["Political", "Financial", "Geopolitical"]):
    for t_idx, col, lb in [(ti, C[1], "tau = 0.05 (GaR)"), (tm, C[0], "tau = 0.50 (median)")]:
        dr = RI["draws"][:, t_idx, ii["AI"]][:, None] + RI["draws"][:, t_idx, ii["AIx" + var]][:, None] * rvals[None, :]
        pt = RI["beta"][t_idx, ii["AI"]] + RI["beta"][t_idx, ii["AIx" + var]] * rvals
        ax.fill_between(rvals, np.percentile(dr, 5, 0), np.percentile(dr, 95, 0), color=col, alpha=0.15, lw=0)
        ax.plot(rvals, pt, color=col, label=lb)
    ax.axhline(0, color=INK, lw=0.7); ax.set_xlabel(f"{nice} risk (z)"); ax.set_title(nice + " risk", loc="left")
axs[0].set_ylabel("Effect of +1 s.d. AI readiness (pp)"); axs[0].legend(fontsize=8)
fig.tight_layout()
save(fig, "fig17_marginal_effect_ci", "Conditional marginal effect of AI readiness on the 5th and 50th percentiles of next-year growth across risk levels, with 90% country-cluster bootstrap bands.")

# ============================================================ skew-t fitting (Adrian et al. 2019)
QFIT = [0.05, 0.25, 0.50, 0.75, 0.95]
jfit = [int(np.argmin(np.abs(GT - t))) for t in QFIT]


def fit_skewt(qs):
    def loss(p):
        a, b, loc, ls = np.exp(p[0]), np.exp(p[1]), p[2], np.exp(p[3])
        return np.sum((stats.jf_skew_t.ppf(QFIT, a, b, loc=loc, scale=ls) - qs) ** 2)
    best = None
    for a0 in (1.0, 3.0):
        for b0 in (1.0, 3.0):
            r = optimize.minimize(loss, [np.log(a0), np.log(b0), qs[2], np.log(max((qs[3] - qs[1]) / 1.3, 0.3))],
                                  method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-8})
            if best is None or r.fun < best.fun:
                best = r
    p = best.x
    return stats.jf_skew_t(np.exp(p[0]), np.exp(p[1]), loc=p[2], scale=np.exp(p[3]))


def profile_quantiles(**over):
    return np.array([predict(G, j, **over) for j in jfit])


# ============================================================ F18 predictive densities 1x3
xg = np.linspace(-14, 12, 400)
fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
GAR_TABLE = []
for ax, var, nice in zip(axs, ["POL", "FIN", "GEO"], ["political", "financial", "geopolitical"]):
    for a_sd, col, lb in [(-1.0, C[1], "Low AI (-1 s.d.)"), (1.0, C[0], "High AI (+1 s.d.)")]:
        dist = fit_skewt(profile_quantiles(AI=a_sd, **{var: 1.5}))
        ax.plot(xg, dist.pdf(xg), color=col, label=lb); ax.fill_between(xg, dist.pdf(xg), color=col, alpha=0.08)
        g05 = dist.ppf(0.05); ax.axvline(g05, color=col, ls=":", lw=1.3)
        GAR_TABLE.append({"risk": nice, "AI": lb, "GaR5": g05, "median": dist.ppf(0.5), "P(g<0)": dist.cdf(0)})
    ax.set_title(f"High {nice} risk (+1.5 s.d.)", loc="left"); ax.set_xlabel("GDP growth t+1 (%)")
axs[0].set_ylabel("Density"); axs[0].legend(fontsize=8)
fig.tight_layout()
pd.DataFrame(GAR_TABLE).to_csv(os.path.join(ROOT, "output", "gar_densities.csv"), index=False)

# ---- revision: bootstrap 90% intervals for Table 5 and how many country-years lie near each profile
def _prof_q(bd):
    e = mmqr(bd, Y, XI, QFIT, unit="region")
    a_, d_ = e["fe_mean"]; rows = []
    for var in ["POL", "FIN", "GEO"]:
        for a_sd in (-1.0, 1.0):
            x = xbar.copy(); x["AI"] = a_sd; x[var] = 1.5
            x["AIxPOL"], x["AIxFIN"], x["AIxGEO"] = x["AI"] * x["POL"], x["AI"] * x["FIN"], x["AI"] * x["GEO"]
            rows.append(a_ + d_ * e["q"] + e["beta"] @ x[XI].values)
    return np.array(rows)
_qd = np.array(cluster_boot(_prof_q, S))
def _fit_stats(qs):
    try:
        dd_ = fit_skewt(qs); return [dd_.ppf(0.05), dd_.ppf(0.5), dd_.cdf(0)]
    except Exception:
        return [np.nan] * 3
_st = Parallel(n_jobs=NJ)(delayed(_fit_stats)(_qd[b, r]) for b in range(len(_qd)) for r in range(6))
_st = np.array(_st).reshape(len(_qd), 6, 3)
GT5 = pd.DataFrame(GAR_TABLE)
for k, c in enumerate(["GaR5", "median", "P(g<0)"]):
    GT5[c + "_lo"] = np.nanpercentile(_st[:, :, k], 5, axis=0)
    GT5[c + "_hi"] = np.nanpercentile(_st[:, :, k], 95, axis=0)
near = []
for var in ["POL", "FIN", "GEO"]:
    for a_sd in (-1.0, 1.0):
        m_ = (np.abs(S.AI - a_sd) <= 0.5) & (np.abs(S[var] - 1.5) <= 0.5)
        near.append({"n_obs": int(m_.sum()), "n_econ": int(S.loc[m_, "iso3"].nunique()),
                     "examples": ", ".join(S.loc[m_, "name"].value_counts().index[:4])})
GT5 = pd.concat([GT5, pd.DataFrame(near)], axis=1)
GT5["B"] = len(_qd)
GT5.to_csv(os.path.join(ROOT, "output", "gar_densities.csv"), index=False)
print(GT5.round(2).to_string(), flush=True)
save(fig, "fig18_predictive_densities", "Predictive growth densities (Jones-Faddy skewed-t fitted to MMQR quantiles) for low vs high AI readiness under elevated (+1.5 s.d.) political, financial and geopolitical risk. Dotted lines: Growth-at-Risk (5th percentile).")

# ============================================================ F19 3D waterfall of densities across AI
fig = plt.figure(figsize=(9.5, 6.6)); ax = fig.add_subplot(111, projection="3d")
alist = np.linspace(-1.8, 2.0, 12)
cols = SEQ(np.linspace(0.3, 1, len(alist)))
for a_sd, col in zip(alist, cols):
    dist = fit_skewt(profile_quantiles(AI=a_sd, POL=1.0, GEO=1.0))
    zz = dist.pdf(xg)
    ax.plot(xg, np.full_like(xg, to_airi(a_sd)), zz, color=col, lw=1.6)
    verts = [list(zip(np.r_[xg[0], xg, xg[-1]], np.r_[0, zz, 0]))]
    ax.add_collection3d(PolyCollection(verts, facecolors=[col], alpha=0.25), zs=to_airi(a_sd), zdir="y")
    ax.scatter([dist.ppf(0.05)], [to_airi(a_sd)], [0], color=C[1], s=14)
ax.set_xlabel("GDP growth t+1 (%)"); ax.set_ylabel("AIRI"); ax.set_zlabel("Density"); ax.view_init(26, -62); style3d(ax)
ax.set_title("Predictive densities across AI readiness (high political & geopolitical risk)\norange dots = Growth-at-Risk")
save(fig, "fig19_3d_density_waterfall", "Waterfall of predictive growth densities across AI readiness levels for an economy facing +1 s.d. political and geopolitical risk; orange markers show the 5th percentile (GaR) moving right as AI readiness rises.")

# ============================================================ fitted GaR per observation
BI = R["inter"]; j5 = BI["taus"].index(0.05); j50 = BI["taus"].index(0.5)
est = BI["est"]
S["GaR"] = est["a"] + est["d"] * BI["q"][j5] + S[BI["X"]].values @ BI["beta"][j5]
S["Q50"] = est["a"] + est["d"] * BI["q"][j50] + S[BI["X"]].values @ BI["beta"][j50]
S["AI_terc"] = pd.qcut(S.AIRI, 3, labels=["Low AI", "Middle AI", "High AI"])
S.to_csv(os.path.join(ROOT, "output", "fitted_gar.csv"), index=False)

# ============================================================ F20 GaR over time by AI tercile
fig, ax = plt.subplots(figsize=(8.8, 4.3))
for k, (t, col) in enumerate(zip(["Low AI", "Middle AI", "High AI"], [C[1], C[3], C[0]])):
    s = S[S.AI_terc == t].groupby("year")
    ax.plot(s.GaR.mean().index + 1, s.GaR.mean(), color=col, marker="o", label=f"{t}: GaR (Q05)")
    ax.plot(s.Q50.mean().index + 1, s.Q50.mean(), color=col, ls="--", lw=1.2)
ax.axhline(0, color=INK, lw=0.7); ax.set_ylabel("Fitted conditional quantile of growth (%)")
ax.set_title("Fitted Growth-at-Risk by AI-readiness tercile (dashed: median)", loc="left"); ax.legend(fontsize=8)
save(fig, "fig20_gar_time_terciles", "Average fitted Growth-at-Risk (5th percentile, solid) and median (dashed) of growth in the outcome year, by AI-readiness tercile.")

# ============================================================ F21 location vs scale
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9))
v8 = BASE + INTER
loc = [G["loc"][I[v]] for v in v8]; scl = [G["scale"][I[v]] for v in v8]
nm8 = [LABEL[v] for v in v8]
axs[0].barh(nm8[::-1], loc[::-1], color=C[0], height=0.6); axs[0].axvline(0, color=INK, lw=0.7); axs[0].set_title("(a) Location effect (mean shift)", loc="left")
axs[1].barh(nm8[::-1], scl[::-1], color=[C[2] if x < 0 else C[1] for x in scl[::-1]], height=0.6)
axs[1].axvline(0, color=INK, lw=0.7); axs[1].set_title("(b) Scale effect (<0 = narrower distribution)", loc="left"); axs[1].set_yticklabels([])
fig.tight_layout()
save(fig, "fig21_location_scale", "MMQR location and scale components. A negative scale coefficient means the regressor compresses the conditional distribution, raising the lower tail more than the upper tail.")

# ============================================================ F22 heterogeneity by income
fig, ax = plt.subplots(figsize=(8, 4.2))
for (k, h), col in zip(R["het"].items(), [C[0], C[1]]):
    ih = h["X"].index("AI")
    ax.fill_between(h["taus"], h["lo"][:, ih], h["hi"][:, ih], color=col, alpha=0.15, lw=0)
    ax.plot(h["taus"], h["beta"][:, ih], color=col, label=f"{k} (N={h['N']})")
ax.axhline(0, color=INK, lw=0.7); ax.set_xlabel("Quantile (tau)"); ax.set_ylabel("Effect of AI readiness (pp per s.d.)")
ax.legend(fontsize=8.5); ax.set_title("AI readiness effect across quantiles, by income group", loc="left")
save(fig, "fig22_heterogeneity_income", "Quantile-varying effect of AI readiness estimated separately for advanced (high-income) and emerging & developing economies, with 90% bootstrap bands.")

# ============================================================ F23 3D bars quantile x income group
H3 = R["het3"]; groups = [g for g in ["High income", "Upper middle income", "Lower middle income", "Low income"] if g in H3]
fig = plt.figure(figsize=(9.5, 6.4)); ax = fig.add_subplot(111, projection="3d")
tt = TAUS
for gi, gname in enumerate(groups):
    h = H3[gname]; ih = h["X"].index("AI")
    vals = h["beta"][:, ih]
    ax.bar3d(np.arange(len(tt)) - 0.3, np.full(len(tt), gi) - 0.3, np.minimum(vals, 0), 0.6, 0.6, np.abs(vals),
             color=INC_COL[gname], alpha=0.85, edgecolor="white", linewidth=0.3, shade=True)
ax.set_xticks(range(len(tt)), [f"{t:.2f}" for t in tt]); ax.set_yticks(range(len(groups)), [g.replace(" income", "") for g in groups])
ax.set_xlabel("Quantile"); ax.set_zlabel("AI coefficient (pp/s.d.)"); ax.view_init(25, -55); style3d(ax)
ax.set_title("AI-readiness effect by quantile and income group")
save(fig, "fig23_3d_bars_income", "Three-dimensional bar chart of the MMQR AI-readiness coefficient by quantile and World Bank income group (point estimates).")

# ============================================================ F24 robustness forest
rob = R["rob"]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
names = list(rob.keys())
for ax, tau, col in zip(axs, [0.05, 0.50], [C[1], C[0]]):
    for k, n in enumerate(names):
        r = rob[n]; ti_ = r["taus"].index(tau); ia = r["X"].index("AI")
        y = len(names) - k
        ax.plot([r["lo95"][ti_, ia], r["hi95"][ti_, ia]], [y, y], color=col, lw=2)
        ax.scatter(r["beta"][ti_, ia], y, color=col, s=36, zorder=3, edgecolor="white")
    ax.axvline(0, color=INK, lw=0.8); ax.set_title(f"AI coefficient at tau = {tau:.2f}", loc="left"); ax.set_xlabel("pp per s.d. (95% CI)")
axs[0].set_yticks(range(len(names), 0, -1), names)
fig.tight_layout()
save(fig, "fig24_robustness_forest", "Robustness of the AI-readiness coefficient at the 5th and 50th percentiles across alternative specifications (95% country-cluster bootstrap intervals).")

# ============================================================ F25 tail asymmetry
fig, ax = plt.subplots(figsize=(7.5, 3.9))
half = [t for t in GT if t < 0.5]
for v, col in [("AI", C[0]), ("AIxPOL", C[6]), ("AIxGEO", C[7])]:
    asym = [G["beta"][list(GT).index(t), I[v]] - G["beta"][int(np.argmin(np.abs(GT - (1 - t)))), I[v]] for t in half]
    ax.plot(half, asym, color=col, marker="o", ms=4, label=LABEL[v])
ax.axhline(0, color=INK, lw=0.7); ax.set_xlabel("tau (lower tail)"); ax.set_ylabel("beta(tau) - beta(1 - tau)")
ax.legend(fontsize=8.5); ax.set_title("Downside vs upside asymmetry of effects", loc="left")
save(fig, "fig25_tail_asymmetry", "Tail asymmetry: difference between the coefficient at quantile tau and at its mirror quantile 1-tau. Positive values mean the regressor lifts the lower tail more than the upper tail.")

# ============================================================ F26 country GaR gains
last = S[S.year == S.year.max()].copy()
xa = last[BI["X"]].copy()
cf = xa.copy(); cf["AI"] = 0.0; cf["AIxPOL"] = 0; cf["AIxFIN"] = 0; cf["AIxGEO"] = 0
last["gain"] = (xa.values - cf.values) @ BI["beta"][j5]
last = last.sort_values("gain")
sel = pd.concat([last.head(12), last.tail(12)])
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(sel.name, sel.gain, color=[C[0] if g > 0 else C[1] for g in sel.gain], height=0.65)
ax.axvline(0, color=INK, lw=0.7); ax.set_xlabel("Contribution of AI readiness to GaR vs sample-average AI (pp)")
ax.set_title(f"AI-readiness contribution to Growth-at-Risk, {int(S.year.max())} conditions", loc="left")
ax.tick_params(axis="y", labelsize=8)
save(fig, "fig26_country_gar_contrib", "Country-level contribution of AI readiness (including its risk interactions) to the 5th-percentile growth forecast, relative to a counterfactual with sample-average AI readiness; 12 largest and 12 smallest.")
last[["iso3", "name", "AIRI", "POL", "FIN", "GEO", "GaR", "gain"]].to_csv(os.path.join(ROOT, "output", "country_gar_contrib.csv"), index=False)

# ============================================================ F27 3D two surfaces POL x GEO for low vs high AI
pv = np.linspace(-2, 2, 30); gv = np.linspace(-2, 2, 30)
P_, G_ = np.meshgrid(pv, gv)
fig = plt.figure(figsize=(9.5, 6.8)); ax = fig.add_subplot(111, projection="3d")
for a_sd, col, lb in [(-1.0, C[1], "Low AI (-1 s.d.)"), (1.0, C[0], "High AI (+1 s.d.)")]:
    Z = np.array([[predict(G, j05, AI=a_sd, POL=p, GEO=g) for p in pv] for g in gv])
    ax.plot_surface(P_, G_, Z, color=col, alpha=0.55, linewidth=0.2, edgecolor="white")
    ax.plot([], [], color=col, lw=6, label=lb)
ax.set_xlabel("Political risk (z)"); ax.set_ylabel("Geopolitical risk (z)"); ax.set_zlabel("GaR: Q(0.05) growth (%)")
ax.view_init(20, -135); style3d(ax); ax.legend(loc="upper left")
ax.set_title("Growth-at-Risk under joint political and geopolitical risk")
save(fig, "fig27_3d_two_surfaces", "Growth-at-Risk surfaces over political and geopolitical risk for low (orange) and high (blue) AI readiness. The vertical gap between surfaces is the protective effect of AI readiness.")

# ============================================================ F28 pooled QR vs MMQR comparison for AI
fig, ax = plt.subplots(figsize=(7.8, 4))
pq = R["pooled_base"]; ia = XB.index("AI")
ax.errorbar(TAUS, [pq[t][0][ia] for t in TAUS], yerr=[1.645 * pq[t][1][ia] for t in TAUS], fmt="o", color=C[1], capsize=3, label="Pooled QR (Koenker-Bassett)")
ib_ = R["base"]["X"].index("AI")
ax.errorbar(np.array(TAUS) + 0.01, R["base"]["beta"][:, ib_], yerr=1.645 * R["base"]["se"][:, ib_], fmt="s", color=C[0], capsize=3, label="MMQR (location-scale)")
ax.axhline(R["ols_base"][0][ia], color=INK2, ls="--", lw=1.2, label="OLS")
ax.axhline(0, color=INK, lw=0.7); ax.set_xlabel("Quantile"); ax.set_ylabel("AI coefficient (pp per s.d.)"); ax.legend(fontsize=8)
ax.set_title("Estimator comparison for the AI-readiness effect", loc="left")
save(fig, "fig28_estimator_comparison", "AI-readiness coefficient across quantiles: pooled Koenker-Bassett quantile regression vs MMQR (both with region and year fixed effects) vs OLS; bars are 90% intervals.")

pickle.dump(CAPTIONS, open(os.path.join(ROOT, "output", "captions.pkl"), "wb"))
print("figures done:", len(CAPTIONS))
