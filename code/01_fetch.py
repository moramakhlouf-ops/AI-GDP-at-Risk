"""Step 1 - Download raw data.
Sources
  * World Bank WDI bulk indicator CSVs (api.worldbank.org/v2/en/indicator/<code>?downloadformat=csv)
  * Worldwide Governance Indicators (WGI) full dataset (World Bank)
  * Caldara & Iacoviello (2022) Geopolitical Risk index (matteoiacoviello.com)
Output: data/raw/*
"""
import os, io, time, zipfile, requests, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
os.makedirs(RAW, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (research data download)"}

WDI = {
    "NY.GDP.MKTP.KD.ZG": "gdp_growth", "NY.GDP.PCAP.PP.KD": "gdppc_ppp",
    "NE.GDI.TOTL.ZS": "investment", "NE.TRD.GNFS.ZS": "trade_open", "SP.POP.GROW": "pop_growth",
    "FP.CPI.TOTL.ZG": "inflation", "BN.CAB.XOKA.GD.ZS": "current_account",
    "FI.RES.TOTL.MO": "reserves_months", "FS.AST.PRVT.GD.ZS": "private_credit",
    "IT.NET.USER.ZS": "internet_users", "IT.NET.BBND.P2": "broadband", "IT.CEL.SETS.P2": "mobile_subs",
    "IT.NET.SECR.P6": "secure_servers", "TX.VAL.TECH.MF.ZS": "hightech_exports",
    "BX.GSR.CCIS.ZS": "ict_service_exports", "SE.TER.ENRR": "tertiary_enrol",
    "EG.ELC.ACCS.ZS": "electricity_access",
}


def get(url, timeout=150, tries=6):
    for k in range(tries):
        try:
            r = requests.get(url, timeout=timeout, headers=UA)
            if r.status_code == 200 and len(r.content) > 500:
                return r
        except Exception as e:
            print("  retry", k, url[-60:], type(e).__name__, flush=True)
        time.sleep(4 * (k + 1))
    raise RuntimeError("failed " + url)


def wdi_bulk(code, name):
    out = os.path.join(RAW, f"wb_{name}.csv")
    meta = os.path.join(RAW, "wb_countries.csv")
    if os.path.exists(out) and os.path.getsize(out) > 50000 and os.path.exists(meta):
        return
    r = get(f"https://api.worldbank.org/v2/en/indicator/{code}?downloadformat=csv")
    z = zipfile.ZipFile(io.BytesIO(r.content))
    data = [n for n in z.namelist() if n.startswith("API_")][0]
    df = pd.read_csv(z.open(data), skiprows=4)
    yrs = [str(y) for y in range(2014, 2025) if str(y) in df.columns]
    long = df.melt(id_vars=["Country Name", "Country Code"], value_vars=yrs, var_name="year", value_name=name)
    long = long.rename(columns={"Country Name": "country", "Country Code": "iso3"})
    long["year"] = long["year"].astype(int)
    long.to_csv(out, index=False)
    if not os.path.exists(meta):
        mn = [n for n in z.namelist() if n.startswith("Metadata_Country")][0]
        m = pd.read_csv(z.open(mn))
        m = m.rename(columns={"Country Code": "iso3", "Region": "region", "IncomeGroup": "income", "TableName": "name"})
        m[["iso3", "name", "region", "income"]].to_csv(meta, index=False)
    print("ok", name, len(long), flush=True)


def wgi():
    out = os.path.join(RAW, "wgi.xlsx")
    if os.path.exists(out):
        return
    for url in ["https://www.worldbank.org/content/dam/sites/govindicators/doc/wgidataset.xlsx",
                "https://www.worldbank.org/content/dam/sites/govindicators/doc/wgidataset_excel.zip"]:
        try:
            r = get(url, timeout=200, tries=3)
            open(out if url.endswith("xlsx") else out.replace(".xlsx", ".zip"), "wb").write(r.content)
            print("ok wgi", url, len(r.content))
            return
        except Exception as e:
            print("wgi fail", url, e)


def gpr():
    out = os.path.join(RAW, "gpr.xls")
    if not os.path.exists(out):
        open(out, "wb").write(get("https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls").content)
    print("ok gpr")


if __name__ == "__main__":
    for c, n in WDI.items():
        try:
            wdi_bulk(c, n)
        except Exception as e:
            print("FAIL", n, e, flush=True)
    wgi()
    gpr()
