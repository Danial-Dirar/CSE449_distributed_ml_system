#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import re
from pathlib import Path

CSV_PATH = "GodaGari-Amtoli.csv"
OUTPUT = "heatmap.png"

MONTHS = [
    "JANUARY","FEBRUARY","MARCH","APRIL","MAY","JUNE",
    "JULY","AUGUST","SEPTEMBER","OCTOBER","NOVEMBER","DECEMBER"
]

def normalize_quotes(s: str) -> str:
    """Normalize curly quotes to ASCII and trim."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    s = str(s)
    s = s.replace("’", "'").replace("`", "'").replace("“", '"').replace("”", '"')
    # collapse multiple double-apostrophes into a single double-quote
    s = s.replace("''''", '"').replace("'''", '"').replace("''", '"')
    # remove spaces and stray commas
    s = s.replace(",", "").strip()
    return s

def parse_temp(value):
    """
    Convert strings like 46'30'' or 81'2' to decimal degrees: deg + min/60.
    Accepts plain floats, returns NaN on failure. Robust to noisy quotes.
    """
    if pd.isna(value) or value == "":
        return np.nan
    s = normalize_quotes(value)
    # keep only digits, dot, apostrophe, double quote
    s = re.sub(r"[^0-9.'\"]", "", s)
    if s == "":
        return np.nan

    # If no quotes present, try plain float directly
    if "'" not in s and '"' not in s:
        try:
            return float(s)
        except:
            return np.nan

    # Split once at the first apostrophe to get degrees and the rest
    if "'" in s:
        deg_part, rest = s.split("'", 1)
        try:
            deg = int(deg_part) if deg_part != "" else 0
        except:
            # fallback: take leading digits as degrees
            mdeg = re.match(r"(\d+)", deg_part)
            deg = int(mdeg.group(1)) if mdeg else 0
        # Try to find minutes (up to 2 digits)
        mins = 0.0
        # 1) digits followed by a double-quote
        m = re.search(r"(\d{1,2})(?=\")", rest)
        if m:
            mins = float(m.group(1))
        else:
            # 2) last 1–2 digits anywhere in rest
            m2 = re.search(r"(\d{1,2})$", rest)
            if m2:
                mins = float(m2.group(1))
            else:
                # 3) any two consecutive digits in rest
                m3 = re.search(r"(\d{1,2})", rest)
                if m3:
                    mins = float(m3.group(1))
        return deg + mins / 60.0

    # Fallback if only double-quote present (treat whole as degrees)
    try:
        return float(re.sub(r"[^\d.]", "", s))
    except:
        return np.nan

def load_with_multilevel(csv_path: str) -> pd.DataFrame:
    """Read CSV with two header rows and flatten column names."""
    df = pd.read_csv(csv_path, header=[0, 1])
    new_cols = []
    for a, b in df.columns:
        a = "" if pd.isna(a) else str(a).strip()
        b = "" if pd.isna(b) else str(b).strip()
        if b == "":
            new_cols.append(a)
        else:
            new_cols.append(f"{a}_{b}")
    df.columns = new_cols
    return df

def build_monthly_averages(df: pd.DataFrame) -> pd.DataFrame:
    """Parse temps and average 1st/2nd tests per month into a tidy frame."""
    monthly = {}
    for m in MONTHS:
        c1 = f"{m}_1st test"
        c2 = f"{m}_2nd test"
        vals = None
        if c1 in df.columns and c2 in df.columns:
            v1 = df[c1].apply(parse_temp)
            v2 = df[c2].apply(parse_temp)
            vals = pd.concat([v1, v2], axis=1).mean(axis=1)
        elif c1 in df.columns:
            vals = df[c1].apply(parse_temp)
        elif c2 in df.columns:
            vals = df[c2].apply(parse_temp)
        else:
            # Fallback: any month-matching columns
            cols = [c for c in df.columns if c.startswith(m)]
            if cols:
                vals = df[cols].applymap(parse_temp).mean(axis=1)
        monthly[m] = vals
    out = pd.DataFrame(monthly)
    if "YEAR" in df.columns:
        out["YEAR"] = pd.to_numeric(df["YEAR"], errors="coerce")
    return out

def main():
    if not Path(CSV_PATH).exists():
        raise FileNotFoundError(f"CSV not found at {CSV_PATH}")
    # Load, flatten headers, and compute monthly averages
    df_raw = load_with_multilevel(CSV_PATH)
    month_df = build_monthly_averages(df_raw)

    # Keep rows with at most 2 missing months to avoid bias (drop partial last year)
    month_only = month_df[MONTHS].copy()
    keep_mask = month_only.isna().sum(axis=1) <= 2
    month_only = month_only[keep_mask]

    # If everything parsed to NaN, raise a helpful error
    if month_only.dropna(how="all").empty:
        raise ValueError("All parsed monthly values are NaN. Check parsing rules and CSV encoding.")

    # Correlation matrix
    corr = month_only.corr(method="pearson")

    # Plot heatmap (lower triangle)
    plt.figure(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr.round(2),
        mask=mask,
        cmap="coolwarm",
        vmin=-1, vmax=1,
        annot=True,
        annot_kws={"size": 8},
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Pearson r"}
    )
    plt.title("Monthly Temperature Correlation Heatmap (GodaGari–Amtoli)")
    plt.tight_layout()
    plt.savefig(OUTPUT, dpi=300, bbox_inches="tight")
    print(f"Saved {OUTPUT}")

if __name__ == "__main__":
    main()
