"""Step 1c - Data added in the revision (December 2026).
- WGI 2026 update (data through 2025), full series 1996-2025, World Bank API source 3
  (the 2025 methodology revision recalculated all historical estimates, so the whole series is replaced).
- Extra controls: natural-resource rents, tourism receipts, GNI growth (Ireland), public debt (OWID/IMF),
  Economic Complexity Index (Harvard Growth Lab Atlas), COVID-19 stringency (OxCGRT).
- AI-specific measure: AI scholarly publications (OWID / CSET).
- Global financial conditions: VIX (CBOE), annual average.
- Long panel (2000-2024) versions of the WDI series used to build AIRI and the controls.
Outputs go to data/raw/ (long-panel WDI files to data/raw/long/).
"""
import os, io, zipfile, time, json, datetime, requests, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
LONG = os.path.join(RAW, "long")
os.makedirs(LONG, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (research data download)"}


def get(url, timeout=180, tries=4, **kw):
    for k in range(tries):
        try:
            r = requests.get(url, timeout=timeout, headers=UA, **kw)
            if r.status_code == 200:
                return r
            print("  status", r.status_code, url[-70:], flush=True)
        except Exception as e:
            print("  retry", k, url[-70:], type(e).__name__, flush=True)
        time.sleep(4 * (k + 1))
    raise RuntimeError("failed " + url)


def wgi_api():
    out = os.path.join(RAW, "wgi_api.csv")
    rows, meta = [], {}
    for ind in ["PV", "GE", "RQ", "RL", "CC", "VA"]:
        r = get(f"https://api.worldbank.org/v2/country/all/indicator/GOV_WGI_{ind}.EST",
                params={"source": 3, "format": "json", "date": "1996:2025", "per_page": 20000})
        js = r.json()
        meta[ind] = js[0].get("lastupdated")
        for d in js[1] or []:
            rows.append({"iso3": d["countryiso3code"], "year": int(d["date"]), "ind": ind, "value": d["value"]})
        print("wgi", ind, len(js[1] or []), js[0].get("lastupdated"), flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    open(os.path.join(RAW, "wgi_api_vintage.txt"), "w").write(
        f"World Bank WGI, 2026 update (source 3), lastupdated={meta}, downloaded {datetime.date.today()}")


def wdi(code, name, folder, y0, y1):
    out = os.path.join(folder, f"wb_{name}.csv")
    if os.path.exists(out):
        return
    r = get(f"https://api.worldbank.org/v2/en/indicator/{code}?downloadformat=csv")
    z = zipfile.ZipFile(io.BytesIO(r.content))
    data = [n for n in z.namelist() if n.startswith("API_")][0]
    df = pd.read_csv(z.open(data), skiprows=4)
    yrs = [str(y) for y in range(y0, y1 + 1) if str(y) in df.columns]
    long = df.melt(id_vars=["Country Name", "Country Code"], value_vars=yrs, var_name="year", value_name=name)
    long = long.rename(columns={"Country Name": "country", "Country Code": "iso3"})
    long["year"] = long["year"].astype(int)
    long.to_csv(out, index=False)
    print("ok", name, folder[-4:], flush=True)


EXTRA = {"NY.GDP.TOTL.RT.ZS": "resource_rents", "ST.INT.RCPT.XP.ZS": "tourism_receipts",
         "NY.GNP.MKTP.KD.ZG": "gni_growth", "NY.GDP.MKTP.KD.ZG": "gdp_growth_v2026",
         "NY.GDP.DEFL.KD.ZG": "gdp_deflator", "SP.POP.TOTL": "population"}
LONG_SERIES = {"NY.GDP.MKTP.KD.ZG": "gdp_growth", "NY.GDP.PCAP.PP.KD": "gdppc_ppp", "NE.GDI.TOTL.ZS": "investment",
               "NE.TRD.GNFS.ZS": "trade_open", "SP.POP.GROW": "pop_growth", "IT.NET.USER.ZS": "internet_users",
               "IT.NET.BBND.P2": "broadband", "IT.CEL.SETS.P2": "mobile_subs", "IT.NET.SECR.P6": "secure_servers",
               "EG.ELC.ACCS.ZS": "electricity_access", "SE.TER.ENRR": "tertiary_enrol",
               "TX.VAL.TECH.MF.ZS": "hightech_exports", "BX.GSR.CCIS.ZS": "ict_service_exports"}


def owid(slug, out):
    p = os.path.join(RAW, out)
    if os.path.exists(p):
        return
    r = get(f"https://ourworldindata.org/grapher/{slug}.csv?v=1&csvType=full&useColumnShortNames=true")
    open(p, "wb").write(r.content)
    print("ok owid", slug, flush=True)


def oxcgrt():
    p = os.path.join(RAW, "oxcgrt_stringency_annual.csv")
    if os.path.exists(p):
        return
    r = get("https://raw.githubusercontent.com/OxCGRT/covid-policy-dataset/main/data/OxCGRT_compact_national_v1.csv", timeout=400)
    d = pd.read_csv(io.BytesIO(r.content), usecols=["CountryCode", "Date", "StringencyIndex_Average"], low_memory=False)
    d["year"] = d.Date.astype(str).str[:4].astype(int)
    a = d.groupby(["CountryCode", "year"]).StringencyIndex_Average.mean().reset_index()
    a.columns = ["iso3", "year", "stringency"]
    a.to_csv(p, index=False)
    print("ok oxcgrt", len(a), flush=True)


def vix():
    p = os.path.join(RAW, "vix_annual.csv")
    if os.path.exists(p):
        return
    r = get("https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv")
    d = pd.read_csv(io.BytesIO(r.content))
    d["year"] = pd.to_datetime(d.DATE).dt.year
    d.groupby("year").CLOSE.mean().rename("vix").reset_index().to_csv(p, index=False)
    print("ok vix", flush=True)


def eci():
    p = os.path.join(RAW, "eci_atlas.csv")
    if os.path.exists(p):
        return
    def q(s):
        for k in range(6):
            try:
                js = requests.post("https://atlas.hks.harvard.edu/api/graphql", json={"query": s}, headers=UA, timeout=180).json()
                if "data" in js:
                    time.sleep(0.3)
                    return js
            except Exception:
                pass
            time.sleep(5 * (k + 1))
        raise RuntimeError("atlas query failed")
    locs = q("{ locationCountry { countryId iso3Code } }")["data"]["locationCountry"]
    rows = []
    for L in locs:
        try:
            res = q(f"{{ countryYear(countryId: {int(str(L['countryId']).split('-')[-1])}, yearMin: 1998, yearMax: 2024) {{ year eci }} }}")
            for r_ in res["data"]["countryYear"] or []:
                rows.append({"iso3": L["iso3Code"], "year": r_["year"], "eci": r_["eci"]})
        except Exception as e:
            print("  eci fail", L, e, flush=True)
    pd.DataFrame(rows).to_csv(p, index=False)
    print("ok eci", len(rows), flush=True)


if __name__ == "__main__":
    wgi_api()
    for c, n in EXTRA.items():
        wdi(c, n, RAW, 2014, 2025)
    for c, n in LONG_SERIES.items():
        wdi(c, n, LONG, 1998, 2025)
    owid("annual-scholarly-publications-on-artificial-intelligence", "owid_ai_publications.csv")
    owid("gross-public-sector-debt-as-a-proportion-of-gdp", "owid_public_debt.csv")
    oxcgrt()
    vix()
    eci()
    print("done")
