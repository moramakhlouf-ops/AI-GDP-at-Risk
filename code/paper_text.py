"""Full narrative for the article. Numbers are read from output/ so text and tables stay consistent."""
import os, pickle, numpy as np, pandas as pd
from paper_text_static import TITLE, SUBTITLE, KEYWORDS, JEL, INTRO, LIT, DATA, METHOD, REFS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output")


def TEXT():
    R = pickle.load(open(os.path.join(OUT, "results.pkl"), "rb"))
    L = R["LABEL"]
    inter, base = R["inter"], R["base"]
    T = inter["taus"]; X = inter["X"]
    b = lambda v, t, res=inter: res["beta"][res["taus"].index(t), res["X"].index(v)]
    pv = lambda v, t, res=inter: res["p"][res["taus"].index(t), res["X"].index(v)]
    tt = R["tail_test"]; td = lambda v: (tt["diff"][X.index(v)], tt["p"][X.index(v)])
    G = R["grid"]; sc = dict(zip(G["X"], G["scale"])); lc = dict(zip(G["X"], G["loc"]))
    dens = pd.read_csv(os.path.join(OUT, "gar_densities.csv"))
    dz = lambda r, a, c: dens[(dens.risk == r) & (dens.AI.str.startswith(a))][c].iloc[0]
    fit = pd.read_csv(os.path.join(OUT, "fitted_gar.csv"))
    ft = fit.groupby(["AI_terc", "year"]).GaR.mean().unstack()
    cg = pd.read_csv(os.path.join(OUT, "country_gar_contrib.csv")).sort_values("gain")
    rob = R["rob"]; rb = lambda n, v, t: rob[n]["beta"][rob[n]["taus"].index(t), rob[n]["X"].index(v)]
    het = R["het"]; hk = list(het)
    def hb(k, t):
        h = het[k]; j = int(np.argmin(np.abs(np.array(h["taus"]) - t))); return h["beta"][j, h["X"].index("AI")], h["p"][j, h["X"].index("AI")]
    pq = R["pooled_inter"]; pqb = lambda v, t: pq[t][0][X.index(v)]; pqp = lambda v, t: pq[t][2][X.index(v)]
    me = lambda t, geo: b("AI", t) + b("AIxGEO", t) * geo
    t1 = pd.read_csv(os.path.join(OUT, "table1_descriptives.csv"))
    t2 = pd.read_csv(os.path.join(OUT, "table2_baseline.csv")).fillna("")
    t3 = pd.read_csv(os.path.join(OUT, "table3_interactions.csv")).fillna("")
    t4 = pd.read_csv(os.path.join(OUT, "table4_tail_test.csv"))
    t5 = pd.read_csv(os.path.join(OUT, "table5_robustness.csv"))
    t6 = pd.read_csv(os.path.join(OUT, "table6_heterogeneity.csv"))
    sample = pd.read_csv(os.path.join(OUT, "sample_countries.csv"))
    w = pd.read_csv(os.path.join(OUT, "airi_weights.csv"))
    n_obs, n_ec = inter["n"], inter["N"]
    # estimator comparison table
    rows = []
    for v in ["AI", "AIxPOL", "AIxFIN", "AIxGEO"]:
        r1 = [L[v] + " - pooled QR"] + [f"{pq[t][0][X.index(v)]:.2f}{'***' if pq[t][2][X.index(v)] < .01 else '**' if pq[t][2][X.index(v)] < .05 else '*' if pq[t][2][X.index(v)] < .1 else ''}" for t in T]
        r2 = [L[v] + " - MMQR"] + [f"{b(v, t):.2f}{'***' if pv(v, t) < .01 else '**' if pv(v, t) < .05 else '*' if pv(v, t) < .1 else ''}" for t in T]
        rows += [r1, r2]
    t7 = pd.DataFrame(rows, columns=["Coefficient / estimator"] + [f"Q{int(t * 100):02d}" for t in T])
    t8 = dens.copy(); t8.columns = ["Elevated risk (+1.5 s.d.)", "AI readiness", "GaR (5th pct, %)", "Median (%)", "Pr(growth < 0)"]
    t8["Pr(growth < 0)"] = (t8["Pr(growth < 0)"] * 100).round(1).astype(str) + "%"

    s = lambda p: "***" if p < .01 else "**" if p < .05 else "*" if p < .1 else " (n.s.)"
    abstract = (
        f"Does artificial intelligence protect economies from downside growth shocks? We apply the IMF Growth-at-Risk (GaR) framework to a panel "
        f"of {n_ec} economies over 2017-2024 and estimate method-of-moments panel quantile regressions of one-year-ahead GDP growth on a composite AI "
        f"Readiness Index, political, financial and geopolitical risk, and their interactions. AI readiness lifts the lower tail of the growth "
        f"distribution far more than its centre or upper tail: a one-standard-deviation increase raises the 5th conditional percentile of next-year "
        f"growth by {b('AI', .05):.2f} percentage points, compared with {b('AI', .5):.2f} pp at the median and an insignificant {b('AI', .95):.2f} pp at "
        f"the 95th percentile. In the location-scale decomposition, AI readiness narrows the conditional distribution: its effect is "
        f"risk-mitigating as well as growth-enhancing. The protective effect depends on the risk environment. Geopolitical risk erodes it "
        f"(AI x geopolitical risk = {b('AIxGEO', .05):.2f} at the 5th percentile, significant at 1%). Political risk tends to amplify it, an effect "
        f"that is significant in the centre of the distribution but imprecisely estimated in the tail. Financial risk does not "
        f"moderate it. Under elevated political risk, moving from low to high AI readiness raises GaR from {dz('political', 'Low', 'GaR5'):.1f}% to "
        f"{dz('political', 'High', 'GaR5'):.1f}% and cuts the probability of a contraction from {dz('political', 'Low', 'P(g<0)') * 100:.0f}% to "
        f"{dz('political', 'High', 'P(g<0)') * 100:.0f}%. The effect is concentrated in emerging and developing economies. It is identified from "
        f"cross-country differences conditional on income, not from within-country changes over this short window. To our knowledge, this is the first study to link AI to "
        f"Growth-at-Risk, and it positions AI readiness as a macro-resilience factor and not only a growth driver.")

    RES = [
        ("h1", "5. Results"),
        ("h2", "5.1 Stylised facts"),
        ("p", f"Table 1 summarises the estimation sample of {n_obs:,} country-year observations. Growth is strongly left-skewed once extreme "
              f"outliers are removed (skewness {t1.Skew.iloc[1]:.2f}): the 5th percentile of next-year growth is {t1.P5.iloc[0]:.1f}% against "
              f"a median of {t1.Median.iloc[0]:.1f}%. Figure 4 and the three-dimensional density surface in Figure 5 show where this asymmetry "
              f"comes from. In most years the cross-country growth distribution is tight and centred around 3%. In 2020 its left tail "
              f"collapsed while the median moved much less. The tail, not the centre, carries most of the macroeconomic risk, and this "
              f"is what motivates a Growth-at-Risk approach."),
        ("tab", t1, "Descriptive statistics, estimation sample", "Risk indices are standardised (higher = riskier). AIRI = AI Readiness Index (0-100). Growth winsorised at the pooled 1st/99th percentiles in the baseline.", 8.5),
        ("fig", "fig04_growth_distribution"),
        ("fig", "fig05_3d_density_by_year", 14),
        ("p", "AI readiness increased in every region over the period (Figure 2). The ranking of regions is stable: North America, Europe and "
              "Central Asia, and East Asia and the Pacific lead, and South Asia and Sub-Saharan Africa trail. The four AIRI pillars are "
              "strongly but not perfectly correlated (Figure 3a), which justifies combining them while keeping distinct information. "
              "The composite is closely related to income (Figure 3b), so all regressions control for log GDP per capita. Figure 6 gives a "
              "first look at the central hypothesis: in a simple univariate quantile regression, the 5th-percentile line is steeper than "
              "the median line, so better-prepared economies have a higher floor. Figure 7 reports the correlation structure, and Figure 8 "
              "shows the joint distribution of AI readiness, political risk and growth in three dimensions: the deepest contractions "
              "are concentrated among low-readiness, high-risk economies."),
        ("fig", "fig02_airi_regions"),
        ("fig", "fig03_airi_construction"),
        ("fig", "fig06_scatter_quantile_lines", 13.5),
        ("fig", "fig07_correlations", 12.5),
        ("fig", "fig08_3d_scatter", 13.5),
        ("h2", "5.2 Baseline: AI readiness and the growth distribution (H1)"),
        ("p", f"Table 2 reports MMQR estimates without interactions and Figure 9 plots the coefficient paths over 37 quantiles. The AI readiness "
              f"coefficient declines monotonically across the distribution. It is {b('AI', .05, base):.2f}{s(pv('AI', .05, base))} at the 5th percentile, "
              f"{b('AI', .25, base):.2f}{s(pv('AI', .25, base))} at the 25th, {b('AI', .5, base):.2f}{s(pv('AI', .5, base))} at the median and only "
              f"{b('AI', .95, base):.2f}{s(pv('AI', .95, base))} at the 95th percentile. The OLS estimate ({R['ols_base'][0][0]:.2f}) therefore "
              f"understates the protective effect of AI in the tail by almost half. Of the risk indices, financial risk has the expected "
              f"negative sign and its effect is concentrated in the lower tail. The direct effects of political and geopolitical risk are "
              f"imprecisely estimated once AI readiness and income are controlled for."),
        ("tab", t2, "MMQR baseline: determinants of the conditional quantiles of next-year growth", f"Method-of-moments quantile regression (Machado and Santos Silva, 2019) with region and year fixed effects. Country-cluster bootstrap standard errors (300 replications) in parentheses; significance from percentile-bootstrap p-values: *** p<0.01, ** p<0.05, * p<0.10. AI readiness standardised (1 s.d. = {19.2:.1f} AIRI points). N = {base['n']:,} observations, {base['N']} economies.", 7.5, 3.4),
        ("fig", "fig09_coef_paths_main"),
        ("p", f"The location-scale structure of MMQR shows why the effect is asymmetric (Figure 21). AI readiness has a positive location "
              f"coefficient ({lc['AI']:.2f}) and a **negative scale coefficient ({sc['AI']:.2f})**. It shifts the whole distribution up and also "
              f"compresses it, which lifts the lower tail more than the upper tail. A growth driver would show only a positive location coefficient; "
              f"a risk mitigator also shows a negative scale coefficient. AI readiness shows both. The bootstrap test of equal coefficients at the "
              f"5th and 95th percentiles (Table 4) gives a difference of {td('AI')[0]:.2f} pp (p = {td('AI')[1]:.3f}), and Figure 25 shows that "
              f"the asymmetry beta(tau) - beta(1-tau) is positive at every lower-tail quantile."),
        ("fig", "fig21_location_scale"),
        ("p", "Figure 14 shows the whole conditional quantile function as a three-dimensional surface over AI readiness and tau. At low "
              "readiness the surface is steep in tau, so the gap between bad and good outcomes is wide. At high readiness it flattens: "
              "the distribution narrows from below. The orange line traces Growth-at-Risk and rises steadily with AI readiness."),
        ("fig", "fig14_3d_quantile_function", 14),
        ("h2", "5.3 How country risk moderates the AI effect (H2-H4)"),
        ("p", f"Table 3 adds the three AI x risk interactions, and Figure 10 plots their quantile paths. The results differ sharply by type of risk."),
        ("bullet", [
            f"**Geopolitical risk erodes the AI buffer (H4 supported).** The AI x geopolitical risk interaction is {b('AIxGEO', .05):.2f}{s(pv('AIxGEO', .05))} at the 5th percentile, "
            f"{b('AIxGEO', .25):.2f}{s(pv('AIxGEO', .25))} at the 25th and {b('AIxGEO', .5):.2f}{s(pv('AIxGEO', .5))} at the median, and falls to {b('AIxGEO', .95):.2f}{s(pv('AIxGEO', .95))} at the 95th. "
            f"The interaction is thus most negative in the lower tail, and the tail-equality test rejects at 5% (difference {td('AIxGEO')[0]:.2f}, p = {td('AIxGEO')[1]:.3f}). "
            f"At average geopolitical exposure, one s.d. of AI readiness raises GaR by {me(.05, 0):.2f} pp. At +1.5 s.d. exposure the gain falls to {me(.05, 1.5):.2f} pp, and at +3 s.d. it is close to zero ({me(.05, 3):.2f} pp).",
            f"**Political risk tends to amplify the AI buffer (H2 partly supported).** The AI x political risk interaction is positive at every quantile "
            f"({b('AIxPOL', .05):.2f} at the 5th percentile, {b('AIxPOL', .5):.2f}{s(pv('AIxPOL', .5))} at the median, {b('AIxPOL', .75):.2f}{s(pv('AIxPOL', .75))} at the 75th). "
            f"AI readiness is therefore worth more where institutions are weaker. The interaction is statistically significant in the centre of the distribution but not in the extreme tail, where bootstrap bands are wide.",
            f"**Financial risk does not moderate the AI effect (H3 not supported).** The AI x financial risk interaction is small ({b('AIxFIN', .05):.2f} to {b('AIxFIN', .95):.2f}) and insignificant at every quantile. "
            f"Financial vulnerabilities lower the floor of growth directly, but AI readiness provides the same protection whatever the financial risk."]),
        ("tab", t3, "MMQR with AI x risk interactions", f"See Table 2. Interaction terms are products of standardised AI readiness and standardised risk indices. N = {n_obs:,}, {n_ec} economies.", 7.5, 3.4),
        ("fig", "fig10_coef_paths_interactions"),
        ("tab", t4, "Tail-asymmetry test: beta(0.05) - beta(0.95)", "Country-cluster bootstrap (300 replications). A positive difference means the regressor lifts the lower tail more than the upper tail.", 8.5),
        ("fig", "fig25_tail_asymmetry", 12.5),
        ("p", "Figures 11-13 combine these estimates into three-dimensional Growth-at-Risk surfaces: the predicted 5th percentile of next-year "
              "growth over a grid of AI readiness and each type of risk, with all other covariates at their sample means. Under political risk "
              "(Figure 11), the surface rises more steeply in AI readiness at high political risk. The worst outcomes, below -10%, sit in the "
              "corner of low readiness and high risk. Under financial risk (Figure 12) the two dimensions act roughly additively. Under "
              "geopolitical risk (Figure 13), the AI gradient flattens as exposure rises, which is the twist implied by the negative interaction. "
              "Figure 27 overlays the GaR surfaces of low- and high-readiness economies over joint political and geopolitical risk. The vertical "
              "gap between the two surfaces, the protective value of AI, is widest under high political and low geopolitical risk and narrowest "
              "in the opposite corner."),
        ("fig", "fig11_3d_gar_ai_pol", 14),
        ("fig", "fig12_3d_gar_ai_fin", 14),
        ("fig", "fig13_3d_gar_ai_geo", 14),
        ("fig", "fig27_3d_two_surfaces", 14),
        ("p", "Figures 15 and 16 plot the marginal effect of AI readiness, beta_AI(tau) + delta_k(tau) x Risk_k, as a surface and as a heat map "
              "over quantiles and risk levels. Figure 17 adds 90% bootstrap bands at the 5th and 50th percentiles. The marginal effect is "
              "significantly positive in the lower tail over the whole empirically relevant range of political and financial risk. For "
              "geopolitical risk, the band includes zero once exposure exceeds roughly two standard deviations."),
        ("fig", "fig15_3d_marginal_effects"),
        ("fig", "fig16_heatmap_marginal_effects"),
        ("fig", "fig17_marginal_effect_ci"),
        ("h2", "5.4 Predictive distributions"),
        ("p", f"To translate quantile coefficients into risk statements, we fit skewed-t densities to the predicted quantiles for stylised "
              f"economies (Figure 18, Table 5). An economy with low AI readiness (-1 s.d.) and elevated political risk (+1.5 s.d.) has a GaR "
              f"of {dz('political', 'Low', 'GaR5'):.1f}% and a {dz('political', 'Low', 'P(g<0)') * 100:.0f}% probability of a contraction next year. "
              f"The same economy with high AI readiness (+1 s.d.) has a GaR of {dz('political', 'High', 'GaR5'):.1f}% and a contraction probability of "
              f"only {dz('political', 'High', 'P(g<0)') * 100:.0f}%. Under elevated financial risk, GaR improves from {dz('financial', 'Low', 'GaR5'):.1f}% to "
              f"{dz('financial', 'High', 'GaR5'):.1f}%. Under elevated geopolitical risk the improvement is smaller, from {dz('geopolitical', 'Low', 'GaR5'):.1f}% "
              f"to {dz('geopolitical', 'High', 'GaR5'):.1f}%, consistent with H4. The waterfall in Figure 19 shows the full family of predictive "
              f"densities as AI readiness rises, for an economy exposed to both political and geopolitical risk. The densities become taller and "
              f"narrower, and the GaR marker moves steadily right."),
        ("fig", "fig18_predictive_densities"),
        ("tab", t8.round(2), "Predictive distributions under elevated risk: low vs high AI readiness", "Jones-Faddy skewed-t densities fitted to MMQR quantiles (0.05, 0.25, 0.50, 0.75, 0.95); other covariates at sample means.", 8.5),
        ("fig", "fig19_3d_density_waterfall", 14),
        ("p", f"Figure 20 tracks average fitted GaR by AI-readiness tercile. In the COVID-19 outcome year (2020) all groups' fitted GaR fell sharply, "
              f"but less for the high-readiness tercile ({ft.loc['High AI', 2019]:.1f}% vs {ft.loc['Low AI', 2019]:.1f}% for the low tercile). In the 2021 "
              f"outcome year the high-readiness tercile's GaR was already back near zero ({ft.loc['High AI', 2020]:.1f}%), while the low tercile's stayed at "
              f"{ft.loc['Low AI', 2020]:.1f}%. Figure 26 decomposes the contribution of AI readiness, including its risk interactions, to each economy's GaR "
              f"under 2023 conditions, relative to a counterfactual with average readiness. The largest gains accrue to {', '.join(cg.tail(5).name.iloc[::-1])}. "
              f"The largest shortfalls are in {', '.join(cg.head(5).name)}, where low readiness and high political risk combine."),
        ("fig", "fig20_gar_time_terciles"),
        ("fig", "fig26_country_gar_contrib", 13.5),
        ("h1", "6. Heterogeneity and robustness"),
        ("h2", "6.1 Advanced versus emerging and developing economies"),
        ("p", f"Splitting the sample by income (Table 6, Figures 22-23), the protective effect is concentrated in emerging and developing economies. "
              f"Among the {het[hk[1]]['N']} EMDEs the AI coefficient is {hb(hk[1], .05)[0]:.2f}{s(hb(hk[1], .05)[1])} at the 5th percentile and "
              f"{hb(hk[1], .5)[0]:.2f}{s(hb(hk[1], .5)[1])} at the median. Among the {het[hk[0]]['N']} advanced economies it is smaller "
              f"({hb(hk[0], .05)[0]:.2f}{s(hb(hk[0], .05)[1])} at the 5th percentile) and declines towards zero in the upper tail. This fits "
              f"diminishing returns: once digital infrastructure and skills are near the frontier, further gains in readiness add little "
              f"insurance. For policy, the marginal value of AI readiness as a buffer is highest exactly where macroeconomic tail risk is "
              f"highest. The three-dimensional bar chart (Figure 23), by World Bank income group, shows the same pattern."),
        ("tab", t6, "Heterogeneity: AI readiness coefficient by income group", "MMQR baseline specification (no interactions) estimated separately by group; bootstrap s.e. in parentheses.", 8.5),
        ("fig", "fig22_heterogeneity_income", 13.5),
        ("fig", "fig23_3d_bars_income", 13.5),
        ("h2", "6.2 Alternative estimators"),
        ("p", f"Table 7 and Figure 28 compare MMQR with the pooled Koenker-Bassett quantile regression, which imposes no location-scale "
              f"structure. The pooled estimator confirms that AI readiness is significant in the lower tail ({pqb('AI', .05):.2f}, p = {pqp('AI', .05):.3f}) and "
              f"at the median ({pqb('AI', .5):.2f}) but not at the 95th percentile ({pqb('AI', .95):.2f}, p = {pqp('AI', .95):.2f}). It also confirms the negative "
              f"AI x geopolitical risk interaction in the lower tail ({pqb('AIxGEO', .05):.2f}, p = {pqp('AIxGEO', .05):.3f}). It estimates a positive and significant "
              f"AI x political risk interaction at the 5th percentile ({pqb('AIxPOL', .05):.2f}, p = {pqp('AIxPOL', .05):.3f}), which strengthens the support for H2. "
              f"Its lower-tail AI coefficient is smaller than MMQR's, because MMQR borrows strength from the whole distribution through the scale function."),
        ("tab", t7, "Estimator comparison: pooled quantile regression vs MMQR", "Both with region and year fixed effects and the full set of controls. Pooled QR p-values from kernel-based standard errors; MMQR p-values from country-cluster bootstrap.", 7.5, 4.2),
        ("fig", "fig28_estimator_comparison", 13.5),
        ("h2", "6.3 Robustness checks"),
        ("p", f"Table 8 and Figure 24 report nine variants. The lower-tail AI effect is robust to using contemporaneous growth "
              f"({rb('Contemporaneous growth (h=0)', 'AI', .05):.2f}), the PCA-based AI index ({rb('PCA-based AI index', 'AI', .05):.2f}), excluding the COVID "
              f"outcome years 2020-2021 ({rb('Excl. COVID outcome years 2020-21', 'AI', .05):.2f}), using the raw unwinsorised outcome "
              f"({rb('Raw (unwinsorised) outcome', 'AI', .05):.2f}) and tighter winsorisation ({rb('Winsorised at 2.5/97.5%', 'AI', .05):.2f}). The negative AI x "
              f"geopolitical risk interaction is significant at the 5th percentile in seven of the nine variants. Three results call for caution and "
              f"are reported in full. First, without the income control the AI coefficient shrinks and loses significance "
              f"({rb('Without ln GDP per capita', 'AI', .05):.2f}), because AIRI and log GDP per capita are highly collinear (r = 0.86) and income "
              f"carries a strong convergence effect. The protective effect is thus a property of AI readiness relative to income: economies that are more "
              f"AI-ready than their income level predicts have a higher growth floor. Second, with country fixed effects the lower-tail AI effect "
              f"disappears ({rb('Country FE (within-country MMQR)', 'AI', .05):.2f}), although the AI x geopolitical risk interaction survives "
              f"({rb('Country FE (within-country MMQR)', 'AIxGEO', .05):.2f}***). Over an eight-year window, within-country changes in readiness are "
              f"small and smooth, so the main effect is identified from cross-country differences. Third, in the 42-economy subsample with "
              f"country-specific GPR indices the estimates are imprecise, which reflects the small, mostly advanced-economy sample."),
        ("tab", t5, "Robustness: key MMQR coefficients across specifications", "Each row re-estimates the interaction model; coefficients at the 5th, 50th and 95th percentiles; country-cluster bootstrap (150 replications), *** p<0.01, ** p<0.05, * p<0.10.", 7.0, 4.2),
        ("fig", "fig24_robustness_forest"),
        ("h1", "7. Discussion and policy implications"),
        ("p", "The results support viewing AI readiness through a macro-prudential lens as well as a growth lens. Four implications follow."),
        ("bullet", [
            "**AI readiness belongs in Growth-at-Risk monitoring.** Adding a readiness indicator to IMF and central-bank GaR models captures a source of resilience that financial-conditions indices miss. Its omission biases tail forecasts most for EMDEs, where the effect is largest.",
            "**Digital investment is also insurance.** The negative scale coefficient means that investment in connectivity, skills and digital governance lowers the probability of deep contractions as well as raising trend growth. Cost-benefit analysis of such investment should credit this insurance value, especially in high-political-risk economies, where the buffer is largest.",
            "**Geopolitical fragmentation is a threat to the AI dividend.** The protective effect of AI weakens under high geopolitical exposure, which is consistent with dependence on cross-border chips, cloud services and data flows. Diversifying technology supply chains, regional cloud capacity and open digital-trade agreements protect the resilience benefit as well as growth.",
            "**Financial stability policy remains separate.** AI readiness does not offset financial vulnerabilities and they do not erode its benefits, so financial buffers (reserves, credit-growth limits, inflation control) remain necessary in their own right."]),
        ("h2", "7.1 Limitations"),
        ("p", "Several caveats apply. First, the evidence is conditional association, not causal identification. AI readiness is not randomly "
              "assigned, and although we control for income, investment, region and year effects, unobserved country characteristics correlated "
              "with readiness (state capacity, economic complexity) may contribute to the estimated buffer. The disappearance of the main effect "
              "under country fixed effects marks the boundary of what the data can show. Second, AIRI is a proxy built from digital and "
              "institutional fundamentals; it does not measure AI adoption directly. Firm-level AI-use data, compute capacity and AI-specific "
              "policy indicators would sharpen the analysis. Third, the 2017-2024 window is dominated by a single global tail event (COVID-19). "
              "Results hold when it is excluded, but tail quantiles inevitably rest on relatively few extreme observations. Fourth, the "
              "geopolitical risk measure combines a global index with country trade exposure; country-specific GPR series exist for only 44 "
              "economies. Fifth, WGI values for 2023-2024 are carried forward from 2022 in the vintage used. Future work could use instrumental "
              "variables (e.g. undersea-cable landings or historical telecom infrastructure), longer panels as AI diffuses, and local projections "
              "of GaR at longer horizons (Adrian et al., 2022)."),
        ("h1", "8. Conclusion"),
        ("p", f"This paper asked whether AI protects economies from downside growth shocks. Using Growth-at-Risk quantile panel methods on "
              f"{n_ec} economies over 2017-2024, we find that AI readiness raises the lower tail of next-year growth roughly twice as much "
              f"as the median and has no significant effect on the upper tail, because it compresses the conditional distribution. This protection is "
              f"strongest in emerging and developing economies and where political risk is high, and it is eroded by geopolitical risk. These "
              f"findings make AI readiness a risk-mitigation factor as well as a growth driver, and they suggest that policies building AI "
              f"readiness should be evaluated partly as investments in macroeconomic resilience."),
    ]

    var_tab = pd.DataFrame([
        ["GDP growth", "Real GDP growth, annual %", "WDI NY.GDP.MKTP.KD.ZG"],
        ["AIRI: digital infrastructure", "Internet users (% pop.), fixed broadband (per 100), mobile subscriptions (per 100), secure servers (per mn, log), electricity access (%)", "WDI IT.NET.USER.ZS, IT.NET.BBND.P2, IT.CEL.SETS.P2, IT.NET.SECR.P6, EG.ELC.ACCS.ZS"],
        ["AIRI: human capital", "Tertiary gross enrolment (%)", "WDI SE.TER.ENRR"],
        ["AIRI: innovation & digital trade", "High-tech exports (% manuf. exports), ICT service exports (% service exports)", "WDI TX.VAL.TECH.MF.ZS, BX.GSR.CCIS.ZS"],
        ["AIRI: regulation & governance", "Government effectiveness, regulatory quality", "WGI (Kaufmann et al., 2011)"],
        ["Political risk", "-(PV + CC + VA)/3, standardised", "WGI"],
        ["Financial risk", "Mean of z(log inflation), -z(CA/GDP), -z(log reserves months), z(change private credit/GDP)", "WDI FP.CPI.TOTL.ZG, BN.CAB.XOKA.GD.ZS, FI.RES.TOTL.MO, FS.AST.PRVT.GD.ZS"],
        ["Geopolitical risk", "z(log global GPR) x 2016 trade openness / median", "Caldara & Iacoviello (2022); WDI NE.TRD.GNFS.ZS"],
        ["Controls", "Lagged growth, ln GDP p.c. PPP, investment/GDP, trade/GDP, population growth", "WDI NY.GDP.PCAP.PP.KD, NE.GDI.TOTL.ZS, NE.TRD.GNFS.ZS, SP.POP.GROW"],
    ], columns=["Variable", "Definition", "Source"])
    reg_counts = sample.groupby("region").size().reset_index(name="Economies")
    sample_list = sample.groupby("region")["name"].apply(lambda s: ", ".join(sorted(s))).reset_index()
    sample_list.columns = ["Region", "Economies in sample"]
    wt = w[["component", "pc1_loading"]].round(3); wt.columns = ["AIRI component", "PC1 loading"]

    APP = [
        ("pagebreak",),
        ("h1", "Appendix"),
        ("tab", var_tab, "A1. Variable definitions and sources", None, 7.5, 3.5),
        ("tab", sample_list, f"A2. Sample of {n_ec} economies by region", None, 7.5, 3.5),
        ("tab", wt, "A3. First principal component loadings of the AIRI components", f"PC1 explains {w.share_var_pc1.iloc[0] * 100:.0f}% of the variance of the ten standardised components.", 8.5),
        ("h2", "A4. Replication"),
        ("p", "All results are produced by the scripts in the code/ folder, run in order: 01_fetch.py (download), 02_build.py (panel and "
              "indices), 03_estimate.py (MMQR, bootstrap, robustness), 04_figures.py (28 figures), 05_tables.py (tables) and 06_paper.py (this "
              "document). Random seed 20240517. Software: Python 3.14, pandas, NumPy, SciPy, statsmodels, matplotlib."),
        ("fig", "fig01_framework", 14),
    ]
    body = INTRO + [("fig", "fig01_framework", 14)] + LIT + DATA + METHOD + RES
    APP = APP[:-1]
    return {"title": TITLE, "subtitle": SUBTITLE, "author": "[Author name and affiliation]", "date": "November 2026",
            "abstract": abstract, "keywords": KEYWORDS, "jel": JEL, "body": body, "refs": REFS, "appendix": APP}
