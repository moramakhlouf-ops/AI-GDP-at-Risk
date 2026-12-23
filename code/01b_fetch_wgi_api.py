"""Step 1b - Fetch the latest WGI vintage (incl. 2023-2024) from the World Bank API (source 3),
one indicator-year at a time (the endpoint is flaky for large requests).
Output: data/raw/wgi_api.csv  (iso3, year, indicator, value)
"""
import os, time, requests, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "raw", "wgi_api.csv")
IND = ["PV", "GE", "RQ", "RL", "CC", "VA"]
rows = []
for ind in IND:
    for yr in range(2014, 2025):
        url = f"https://api.worldbank.org/v2/country/all/indicator/GOV_WGI_{ind}.EST"
        ok = False
        for k in range(5):
            try:
                r = requests.get(url, params={"source": 3, "format": "json", "date": yr, "per_page": 400}, timeout=120)
                js = r.json()
                for d in js[1] or []:
                    rows.append({"iso3": d["countryiso3code"] or d["country"]["id"], "year": yr, "ind": ind, "value": d["value"]})
                ok = True
                break
            except Exception as e:
                time.sleep(5 * (k + 1))
        print(ind, yr, "ok" if ok else "FAIL", flush=True)
pd.DataFrame(rows).to_csv(OUT, index=False)
print("saved", len(rows))
