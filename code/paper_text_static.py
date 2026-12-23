"""Number-independent narrative sections (introduction, literature, data, method, references)."""

TITLE = "AI and GDP-at-Risk: Does Artificial Intelligence Protect Economies from Downside Growth Shocks Under Country Risk?"
SUBTITLE = "Quantile panel evidence from 150 economies, 2017-2024"
KEYWORDS = ("Growth-at-Risk; artificial intelligence; AI readiness; quantile regression; method-of-moments quantile regression; "
            "political risk; financial risk; geopolitical risk; tail risk; macro-financial resilience")
JEL = "C21, C23, E32, F43, O33, O47"

INTRO = [
    ("h1", "1. Introduction"),
    ("p", "Policy debate on artificial intelligence (AI) has so far been framed almost entirely around the conditional mean of output: "
          "how much faster will economies grow once AI diffuses? Estimates range from modest total-factor-productivity gains over a decade "
          "(Acemoglu, 2025) to a substantial acceleration of aggregate growth (Aghion, Jones and Jones, 2019; Brynjolfsson, Rock and Syverson, 2021). "
          "Yet for finance ministries, central banks and the IMF, the more pressing macroeconomic question is often not the average outcome "
          "but the bad one. The Growth-at-Risk (GaR) framework of Adrian, Boyarchenko and Giannone (2019) and its operational version "
          "in IMF surveillance (Prasad et al., 2019) shifted attention from point forecasts to the entire conditional distribution of "
          "future growth, and in particular to its lower tail."),
    ("p", "This paper brings the two literatures together. We ask whether AI readiness, the capacity of an economy to adopt, "
          "produce and govern AI-based technologies, does more than raise expected growth: does it also **thicken the floor**, "
          "reducing the severity of downside growth outcomes? And because tail events are typically triggered by risk shocks, we ask "
          "how this protective role changes with political, financial and geopolitical risk. An economy that can digitise service delivery, "
          "re-route supply chains through data-driven logistics, keep firms operating remotely, and redeploy skilled labour quickly may "
          "absorb a shock that would otherwise push it into deep recession. Conversely, AI-intensive economies may be more exposed to "
          "geopolitical fragmentation of technology supply chains (semiconductors, cloud, critical minerals), which would make the "
          "protective effect conditional on the risk environment."),
    ("p", "We build a balanced-as-possible panel of 150 economies over 2017-2024 from public sources and construct a composite AI Readiness "
          "Index (AIRI) in the spirit of the IMF AI Preparedness Index (Cazzaniga et al., 2024) and the Government AI Readiness Index "
          "(Oxford Insights), aggregating four pillars: digital infrastructure, human capital, innovation and digital trade, and "
          "regulation and governance. We measure political risk with the Worldwide Governance Indicators, financial risk with an "
          "ICRG-style composite of inflation, external balance, reserve adequacy and credit growth, and geopolitical risk with the "
          "Caldara and Iacoviello (2022) GPR index weighted by each economy's pre-sample trade exposure. We then estimate panel "
          "quantile regressions of one-year-ahead growth using the method-of-moments quantile regression (MMQR) of Machado and Santos "
          "Silva (2019), with risk-AI interaction terms, country-cluster bootstrap inference, and an extensive set of robustness checks."),
    ("p", "The paper makes three contributions. First, to our knowledge it is the first study to link AI readiness to Growth-at-Risk, "
          "positioning AI as a **risk-mitigation factor and not only a growth driver**. Second, it shows how the protective effect of AI "
          "is moderated by different types of country risk, which matters for prioritising policy in fragile versus stable economies. "
          "Third, it provides a transparent, fully reproducible pipeline (data download, index construction, estimation and 28 figures, "
          "including three-dimensional Growth-at-Risk surfaces) that can be updated as new vintages of data appear."),
    ("p", "The remainder of the paper is organised as follows. Section 2 reviews the literature and develops hypotheses. Section 3 "
          "describes the data and the construction of the indices. Section 4 presents the econometric framework. Section 5 reports "
          "the baseline results, the interaction effects and the implied predictive distributions. Section 6 examines heterogeneity and "
          "robustness. Section 7 discusses policy implications and limitations, and Section 8 concludes."),
]

LIT = [
    ("h1", "2. Literature and hypotheses"),
    ("h2", "2.1 Growth-at-Risk"),
    ("p", "Adrian, Boyarchenko and Giannone (2019) showed that financial conditions forecast the lower quantiles of US GDP growth far "
          "better than the median, so the conditional distribution of growth is strongly left-skewed when conditions tighten. "
          "Their approach (quantile regressions whose fitted quantiles are smoothed with a skewed-t distribution) became the backbone "
          "of IMF Growth-at-Risk analysis in the Global Financial Stability Report and in country surveillance (Prasad et al., 2019). "
          "Subsequent work extended GaR to panels of advanced and emerging economies (Adrian et al., 2022), to the euro area "
          "(Figueres and Jarocinski, 2020) and to the term structure of risks, while Plagborg-Moller et al. (2020) cautioned that "
          "out-of-sample gains in tail forecasting can be modest, underlining the need for robust inference. GaR has also been applied "
          "beyond financial conditions, e.g. to climate (Kiley, 2021) and inflation (Lopez-Salido and Loria, 2024), but not to technology "
          "or AI readiness."),
    ("h2", "2.2 AI, productivity and resilience"),
    ("p", "The macroeconomics of AI is dominated by its potential effects on productivity and labour markets. Aghion, Jones and Jones "
          "(2019) model AI as automation of an expanding set of tasks; Acemoglu (2025) derives modest aggregate TFP gains from task-level "
          "evidence; Brynjolfsson, Rock and Syverson (2021) emphasise a productivity J-curve as intangible investment precedes measured gains. "
          "Cross-country work by the IMF (Cazzaniga et al., 2024) shows that advanced economies are both more exposed to AI and better "
          "prepared to benefit from it, through digital infrastructure, human capital, innovation and regulation. A separate strand "
          "documents that digitalisation improved economic resilience during COVID-19: economies and firms with better digital "
          "infrastructure maintained activity through remote work, e-commerce and digital public services (OECD, 2020; World Bank, 2021). "
          "These channels are precisely the ones that matter for the lower tail of growth."),
    ("h2", "2.3 Country risk and growth tails"),
    ("p", "Political instability and weak institutions raise growth volatility and the frequency of growth collapses (Acemoglu et al., 2003; "
          "Aisen and Veiga, 2013). Financial vulnerabilities such as credit booms, high inflation and low reserves raise the probability "
          "of sudden stops and crises (Schularick and Taylor, 2012; Gourinchas and Obstfeld, 2012). Geopolitical risk depresses investment "
          "and raises the probability of disasters (Caldara and Iacoviello, 2022). Each type of risk therefore shifts the lower tail of "
          "the growth distribution, and each may interact with technological capacity differently."),
    ("h2", "2.4 Hypotheses"),
    ("bullet", ["**H1 (tail-protection):** AI readiness raises the lower quantiles of next-year growth by more than the median and upper quantiles, i.e. it compresses the distribution from below.",
                "**H2 (political risk):** the protective effect of AI is larger where political risk is high, because digital state capacity and private digital channels substitute for weak institutions during shocks.",
                "**H3 (financial risk):** financial risk moderates the AI effect; the sign is ambiguous a priori (AI may help firms access finance and absorb liquidity shocks, but AI-intensive investment may also be more credit-dependent).",
                "**H4 (geopolitical risk):** geopolitical risk erodes the protective effect of AI, because AI-ready economies are more integrated into global technology supply chains that fragment under geopolitical stress."]),
]

DATA = [
    ("h1", "3. Data and measurement"),
    ("h2", "3.1 Sample and sources"),
    ("p", "The panel covers 150 economies over 2017-2024 (the outcome, growth in t+1, runs 2018-2024). Countries were selected from the 217 "
          "World Bank economies by data completeness: we retain economies with at least five complete country-years for the outcome, AI "
          "readiness, the three risk indices and the controls, and keep the 150 with the most complete records. The estimation sample "
          "contains 1,044 country-year observations. All data are public and downloaded programmatically: World Development Indicators "
          "(World Bank), the Worldwide Governance Indicators (Kaufmann, Kraay and Mastruzzi, 2011; 2023 update), and the Geopolitical Risk "
          "index of Caldara and Iacoviello (2022). Appendix Table A1 lists all variables and sources."),
    ("h2", "3.2 Dependent variable"),
    ("p", "The dependent variable is annual real GDP growth (WDI, NY.GDP.MKTP.KD.ZG) in year t+1, regressed on conditions in year t, "
          "following the one-year-ahead GaR convention. A small number of extreme observations reflect idiosyncratic episodes (tourism "
          "collapse and rebound in Macao SAR, the oil boom in Guyana, conflict in Libya); in the baseline we winsorise the outcome at "
          "the pooled 1st and 99th percentiles and report raw-outcome results as a robustness check."),
    ("h2", "3.3 AI Readiness Index (AIRI)"),
    ("p", "Because the IMF AI Preparedness Index is available only as a 2023 cross-section and the Government AI Readiness Index changes "
          "methodology across editions, we construct a consistent annual composite from ten indicators grouped into four pillars that "
          "mirror the IMF framework: (i) digital infrastructure: internet users, fixed broadband subscriptions, mobile subscriptions, "
          "secure internet servers (log) and electricity access; (ii) human capital: tertiary enrolment; (iii) innovation and digital trade: "
          "high-technology exports and ICT service exports; (iv) regulation and governance: government effectiveness and regulatory quality. "
          "Each indicator is winsorised at 1%/99%, standardised over the pooled sample, averaged within pillars, and the four pillars are "
          "averaged with equal weights; the composite is rescaled to 0-100. Short gaps (up to three years) in slow-moving structural series "
          "are filled by within-country linear interpolation. As an alternative we use the first principal component of the ten "
          "indicators, which explains 57% of their joint variance."),
    ("h2", "3.4 Country risk indices"),
    ("p", "**Political risk** is the negative of the average standardised WGI scores for political stability and absence of violence, "
          "control of corruption, and voice and accountability (higher = riskier). WGI data run to 2022 in the vintage used; values for "
          "2023-2024 are carried forward, which is innocuous for these slow-moving indicators and affects only the regressors of the "
          "final outcome year. **Financial risk** mirrors the ICRG financial and economic risk ratings: the average of standardised "
          "(log) inflation, the negative of the current account balance (% GDP), the negative of log reserves in months of imports, "
          "and the change in private credit to GDP (a credit-boom signal), requiring at least three of the four components. "
          "**Geopolitical risk** is the log of the annual average global GPR index of Caldara and Iacoviello (2022), standardised and "
          "multiplied by each country's 2016 trade openness relative to the sample median, so that economies more integrated into world "
          "trade are more exposed to global geopolitical tension. For the 44 economies with a country-specific GPR series we use it "
          "directly in a robustness check. All three risk indices are standardised to mean zero and unit variance."),
    ("h2", "3.5 Controls"),
    ("p", "Following the GaR and growth-empirics literatures we control for lagged growth, log GDP per capita (PPP), gross capital formation "
          "(% GDP), trade openness (% GDP) and population growth. Region fixed effects (seven World Bank regions) absorb persistent "
          "regional differences and year fixed effects absorb common global shocks (COVID-19 in 2020, the 2021 rebound, the 2022 energy "
          "and inflation shock), so that the AI effect is identified from cross-country differences in how economies with different "
          "AI readiness fared under the same global conditions."),
]

METHOD = [
    ("h1", "4. Econometric framework"),
    ("h2", "4.1 Growth-at-Risk as a conditional quantile"),
    ("p", "Let g(i,t+1) denote growth of economy i in year t+1 and x(i,t) the vector of conditioning variables observed in year t. "
          "Growth-at-Risk at level tau is the tau-th conditional quantile, GaR_tau(i,t) = Q_tau[g(i,t+1) | x(i,t)], with tau = 0.05 the "
          "headline measure. The baseline specification is"),
    ("eq", "Q_tau[g(i,t+1) | x] = alpha_r(tau) + lambda_t(tau) + beta_1(tau) AI(i,t) + Sum_k gamma_k(tau) Risk_k(i,t) "
           "+ Sum_k delta_k(tau) [AI(i,t) x Risk_k(i,t)] + theta(tau)' Z(i,t),   k in {POL, FIN, GEO}"),
    ("p", "where alpha_r are region effects, lambda_t year effects and Z the controls. AI readiness is standardised (one unit = one "
          "standard deviation of AIRI, about 19 index points), so that the marginal effect of AI on the tau-th quantile is "
          "beta_1(tau) + Sum_k delta_k(tau) Risk_k, with Risk_k measured in standard deviations. H1 implies beta_1(tau) > 0 and "
          "decreasing in tau; H2 implies delta_POL > 0; H4 implies delta_GEO < 0 in the lower tail."),
    ("h2", "4.2 Method-of-moments quantile regression"),
    ("p", "We estimate the model with the method-of-moments quantile regression (MMQR) of Machado and Santos Silva (2019). MMQR assumes a "
          "location-scale data-generating process"),
    ("eq", "g(i,t+1) = a_r + x(i,t)' b + (d_r + x(i,t)' c) U(i,t+1)"),
    ("p", "so that the conditional quantile function is Q_tau = (a_r + d_r q(tau)) + x' (b + c q(tau)), where q(tau) is the tau-th "
          "quantile of the standardised error U. The location parameters b are estimated by within-group OLS, the scale parameters c "
          "by a within-group regression of absolute residuals on x, and q(tau) as the empirical quantile of the standardised residuals. "
          "MMQR has three advantages for this application: it accommodates fixed effects without the incidental-parameter problem that "
          "affects fixed-effect quantile regression in short panels; it produces non-crossing quantiles; and its location-scale "
          "decomposition shows directly whether a regressor shifts the distribution (b) or compresses it (c < 0), which is exactly the "
          "distinction between a growth driver and a risk mitigator."),
    ("h2", "4.3 Inference and comparison estimators"),
    ("p", "Standard errors and confidence intervals come from a country-cluster (block) bootstrap with 300 replications for the baseline "
          "(150-200 for the fine quantile grid and robustness checks), resampling entire country histories to respect serial correlation. "
          "We report percentile-bootstrap p-values, which are robust to the heavy-tailed bootstrap distributions typical of extreme "
          "quantiles. We test the equality of coefficients at tau = 0.05 and 0.95 by bootstrapping the difference. As comparison estimators "
          "we use the pooled quantile regression of Koenker and Bassett (1978) with the same fixed effects, OLS with country-clustered "
          "errors, and a within-country MMQR with country fixed effects."),
    ("h2", "4.4 From quantiles to predictive distributions"),
    ("p", "Following Adrian, Boyarchenko and Giannone (2019), we map the fitted 5th, 25th, 50th, 75th and 95th percentiles for a given "
          "covariate profile into a full predictive density by fitting a four-parameter skewed-t distribution (Jones and Faddy, 2003) "
          "that minimises the squared distance between its quantiles and the fitted ones. This yields the predictive densities, the "
          "probability of negative growth, and the three-dimensional GaR surfaces reported in Section 5."),
]

REFS = [
    "Acemoglu, D. (2025). The simple macroeconomics of AI. Economic Policy, 40(121), 13-58.",
    "Acemoglu, D., Johnson, S., Robinson, J., and Thaicharoen, Y. (2003). Institutional causes, macroeconomic symptoms: volatility, crises and growth. Journal of Monetary Economics, 50(1), 49-123.",
    "Adrian, T., Boyarchenko, N., and Giannone, D. (2019). Vulnerable growth. American Economic Review, 109(4), 1263-1289.",
    "Adrian, T., Grinberg, F., Liang, N., Malik, S., and Yu, J. (2022). The term structure of growth-at-risk. American Economic Journal: Macroeconomics, 14(3), 283-323.",
    "Aghion, P., Jones, B. F., and Jones, C. I. (2019). Artificial intelligence and economic growth. In A. Agrawal, J. Gans and A. Goldfarb (Eds.), The Economics of Artificial Intelligence: An Agenda (pp. 237-282). University of Chicago Press.",
    "Aisen, A., and Veiga, F. J. (2013). How does political instability affect economic growth? European Journal of Political Economy, 29, 151-167.",
    "Brynjolfsson, E., Rock, D., and Syverson, C. (2021). The productivity J-curve: how intangibles complement general purpose technologies. American Economic Journal: Macroeconomics, 13(1), 333-372.",
    "Caldara, D., and Iacoviello, M. (2022). Measuring geopolitical risk. American Economic Review, 112(4), 1194-1225.",
    "Cazzaniga, M., Jaumotte, F., Li, L., Melina, G., Panton, A. J., Pizzinelli, C., Rockall, E., and Tavares, M. M. (2024). Gen-AI: Artificial intelligence and the future of work. IMF Staff Discussion Note SDN/2024/001. International Monetary Fund.",
    "Figueres, J. M., and Jarocinski, M. (2020). Vulnerable growth in the euro area: measuring the financial conditions. Economics Letters, 191, 109126.",
    "Gourinchas, P.-O., and Obstfeld, M. (2012). Stories of the twentieth century for the twenty-first. American Economic Journal: Macroeconomics, 4(1), 226-265.",
    "Jones, M. C., and Faddy, M. J. (2003). A skew extension of the t-distribution, with applications. Journal of the Royal Statistical Society: Series B, 65(1), 159-174.",
    "Kaufmann, D., Kraay, A., and Mastruzzi, M. (2011). The Worldwide Governance Indicators: methodology and analytical issues. Hague Journal on the Rule of Law, 3(2), 220-246.",
    "Kiley, M. T. (2021). Growth at risk from climate change. Finance and Economics Discussion Series 2021-054. Board of Governors of the Federal Reserve System.",
    "Koenker, R. (2004). Quantile regression for longitudinal data. Journal of Multivariate Analysis, 91(1), 74-89.",
    "Koenker, R., and Bassett, G. (1978). Regression quantiles. Econometrica, 46(1), 33-50.",
    "Lopez-Salido, D., and Loria, F. (2024). Inflation at risk. Journal of Monetary Economics, 145, 103570.",
    "Machado, J. A. F., and Santos Silva, J. M. C. (2019). Quantiles via moments. Journal of Econometrics, 213(1), 145-173.",
    "OECD (2020). Digital Economy Outlook 2020. OECD Publishing, Paris.",
    "Oxford Insights (2023). Government AI Readiness Index 2023. Oxford Insights, Malvern.",
    "Plagborg-Moller, M., Reichlin, L., Ricco, G., and Hasenzagl, T. (2020). When is growth at risk? Brookings Papers on Economic Activity, Spring 2020, 167-229.",
    "Prasad, A., Elekdag, S., Jeasakul, P., Lafarguette, R., Alter, A., Feng, A. X., and Wang, C. (2019). Growth at risk: concept and application in IMF country surveillance. IMF Working Paper WP/19/36. International Monetary Fund.",
    "Schularick, M., and Taylor, A. M. (2012). Credit booms gone bust: monetary policy, leverage cycles, and financial crises, 1870-2008. American Economic Review, 102(2), 1029-1061.",
    "World Bank (2021). World Development Report 2021: Data for Better Lives. World Bank, Washington, DC.",
    "World Bank (2025). World Development Indicators. Washington, DC. Accessed November 2026.",
]
