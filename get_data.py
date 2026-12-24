"""Download monthly new car registrations in Sweden (electric cars only).

Source: Transport Analysis / Statistics Sweden, table PersBilarDrivMedel (TAB3277).
Run once:  python get_data.py
"""
from pathlib import Path

import pandas as pd
import requests

URL = "https://api.scb.se/OV0104/v1/doris/en/ssd/TK/TK1001/TK1001A/PersBilarDrivMedel"
OUT = Path(__file__).parent / "data" / "electric_car_registrations.csv"
FIRST_MONTH = "2015M01"


def find(variables, word):
    """Find a table variable by a word in its code or its English name."""
    for v in variables:
        if word in (v["code"] + " " + v["text"]).lower():
            return v
    raise KeyError(f"No variable containing '{word}' in {[v['code'] for v in variables]}")


def main():
    meta = requests.get(URL, timeout=60)
    meta.raise_for_status()
    variables = meta.json()["variables"]
    region, fuel, month = (find(variables, w) for w in ("region", "fuel", "month"))

    # Two-digit codes are Sweden (00) and the counties; four digits are municipalities.
    regions = {c: t for c, t in zip(region["values"], region["valueTexts"]) if len(c) == 2}
    electric = [c for c, t in zip(fuel["values"], fuel["valueTexts"]) if t.lower() == "electricity"]
    months = [m for m in month["values"] if m >= FIRST_MONTH]
    if len(electric) != 1:
        raise ValueError(f"Expected one 'electricity' value, got {fuel['valueTexts']}")

    def pick(variable, values):
        return {"code": variable["code"], "selection": {"filter": "item", "values": values}}

    query = {
        "query": [pick(region, list(regions)), pick(fuel, electric), pick(month, months)],
        "response": {"format": "json"},
    }
    reply = requests.post(URL, json=query, timeout=60)
    reply.raise_for_status()
    reply.encoding = "utf-8-sig"
    body = reply.json()

    keys = [c["code"] for c in body["columns"] if c["type"] != "c"]
    r, m = keys.index(region["code"]), keys.index(month["code"])
    rows = [
        (regions[d["key"][r]], d["key"][m].replace("M", "-"), int(d["values"][0]))
        for d in body["data"]
        if d["values"][0] not in ("..", ".")
    ]
    df = pd.DataFrame(rows, columns=["region", "month", "registrations"])
    # Two old counties were merged into others in 1998, so they are always zero here.
    df = df[~df["region"].str.startswith("former")].sort_values(["region", "month"])
    df.to_csv(OUT, index=False)
    print(f"{len(df)} rows, {df['region'].nunique()} regions, {df['month'].min()} to {df['month'].max()}")


if __name__ == "__main__":
    main()
