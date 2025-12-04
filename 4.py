# campus_energy_dashboard.py
# Requires: pandas, matplotlib
# Folder structure expected:
#   ./data/    -> CSV files (one per building/month)
#   ./output/  -> will be created for exports
# CSV expected columns (customize in CONFIG below):
#   timestamp, kwh, (optional) building

import os
from pathlib import Path
import sys
import traceback
from typing import List, Dict, Optional, Tuple
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# CONFIG: adjust if needed
# -----------------------------
DATA_DIR = Path("./data")
OUTPUT_DIR = Path("./output")
TIMESTAMP_COL = "timestamp"   # change if your time column differs
KWH_COL = "kwh"               # change if energy column differs
BUILDING_COL = "building"     # if missing in files, inferred from filename
TIMEZONE = None               # e.g., "Asia/Kolkata" if you want localization
DATE_FORMATS = [
    "%Y-%m-%d %H:%M:%S",
    "%Y/%m/%d %H:%M",
    "%d-%m-%Y %H:%M",
    "%Y-%m-%d",
]  # tried in order if parsing fails

# -----------------------------
# Task 3: OOP modeling
# -----------------------------
class MeterReading:
    def _init_(self, timestamp: pd.Timestamp, kwh: float):
        self.timestamp = timestamp
        self.kwh = float(kwh)

class Building:
    def _init_(self, name: str):
        self.name = name
        self.meter_readings: List[MeterReading] = []

    def add_reading(self, reading: MeterReading):
        self.meter_readings.append(reading)

    def to_dataframe(self) -> pd.DataFrame:
        if not self.meter_readings:
            return pd.DataFrame(columns=[TIMESTAMP_COL, KWH_COL, BUILDING_COL])
        df = pd.DataFrame(
            [(r.timestamp, r.kwh, self.name) for r in self.meter_readings],
            columns=[TIMESTAMP_COL, KWH_COL, BUILDING_COL],
        )
        return df

    def calculate_total_consumption(self) -> float:
        return sum(r.kwh for r in self.meter_readings)

    def generate_report(self) -> str:
        total = self.calculate_total_consumption()
        if not self.meter_readings:
            return f"Building: {self.name}
No readings available.
"
        ts = [r.timestamp for r in self.meter_readings]
        start = min(ts)
        end = max(ts)
        return (
            f"Building: {self.name}
"
            f"Period: {start} to {end}
"
            f"Total kWh: {total:.2f}
"
            f"Average kWh/reading: {np.mean([r.kwh for r in self.meter_readings]):.2f}
"
        )

class BuildingManager:
    def _init_(self):
        self.buildings: Dict[str, Building] = {}

    def get_or_create(self, name: str) -> Building:
        if name not in self.buildings:
            self.buildings[name] = Building(name)
        return self.buildings[name]

    def to_dataframe(self) -> pd.DataFrame:
        frames = [b.to_dataframe() for b in self.buildings.values()]
        if frames:
            return pd.concat(frames, ignore_index=True)
        return pd.DataFrame(columns=[TIMESTAMP_COL, KWH_COL, BUILDING_COL])

# -----------------------------
# Utility functions
# -----------------------------
def ensure_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def parse_datetime_series(s: pd.Series) -> pd.Series:
    # Try multiple formats, fallback to pandas to_datetime inference
    parsed = None
    for fmt in DATE_FORMATS:
        try:
            parsed = pd.to_datetime(s, format=fmt, errors="coerce")
            if parsed.notna().sum() >= 0.5 * len(s):
                break  # good enough
        except Exception:
            continue
    if parsed is None or parsed.isna().all():
        parsed = pd.to_datetime(s, errors="coerce", utc=False)
    if TIMEZONE:
        try:
            parsed = parsed.dt.tz_localize(TIMEZONE, nonexistent="NaT", ambiguous="NaT")
        except Exception:
            # If already tz-aware, convert
            try:
                parsed = parsed.dt.tz_convert(TIMEZONE)
            except Exception:
                pass
    return parsed

def safe_read_csv(path: Path) -> Optional[pd.DataFrame]:
    try:
        # on_bad_lines is supported in recent pandas; if older, remove it
        df = pd.read_csv(path, on_bad_lines="skip")
        return df
    except FileNotFoundError:
        print(f"[WARN] File not found: {path}", file=sys.stderr)
    except Exception as e:
        print(f"[WARN] Failed to read {path}: {e}", file=sys.stderr)
    return None

def infer_building_name_from_filename(path: Path) -> str:
    # Example: "MainLibrary_2024-11.csv" -> "MainLibrary"
    stem = path.stem
    parts = stem.split("_")
    return parts[0] if parts else stem

# -----------------------------
# Task 1: Data ingestion & validation
# -----------------------------
def load_and_merge_data(data_dir: Path) -> Tuple[pd.DataFrame, List[str]]:
    logs: List[str] = []
    manager = BuildingManager()

    if not data_dir.exists():
        logs.append(f"[ERROR] Data directory missing: {data_dir}")
        return pd.DataFrame(columns=[TIMESTAMP_COL, KWH_COL, BUILDING_COL]), logs

    csv_files = sorted(list(data_dir.glob("*.csv")))
    if not csv_files:
        logs.append("[WARN] No CSV files found in ./data")
        return pd.DataFrame(columns=[TIMESTAMP_COL, KWH_COL, BUILDING_COL]), logs

    for f in csv_files:
        df = safe_read_csv(f)
        if df is None or df.empty:
            logs.append(f"[WARN] Skipped empty/corrupt: {f.name}")
            continue

        # Standardize columns
        cols_lower = {c.lower(): c for c in df.columns}
        # Map flexible names to expected
        ts_col = None
        for candidate in [TIMESTAMP_COL, "time", "datetime", "date"]:
            if candidate in cols_lower:
                ts_col = cols_lower[candidate]
                break

        kwh_col = None
        for candidate in [KWH_COL, "energy_kwh", "consumption", "usage"]:
            if candidate in cols_lower:
                kwh_col = cols_lower[candidate]
                break

        bld_col = None
        for candidate in [BUILDING_COL, "bldg", "facility", "site"]:
            if candidate in cols_lower:
                bld_col = cols_lower[candidate]
                break

        if ts_col is None or kwh_col is None:
            logs.append(f"[WARN] Missing required cols in {f.name}; found: {list(df.columns)}")
            continue

        # Normalize
        df = df.rename(columns={ts_col: TIMESTAMP_COL, kwh_col: KWH_COL})
        if bld_col is not None:
            df = df.rename(columns={bld_col: BUILDING_COL})
        else:
            df[BUILDING_COL] = infer_building_name_from_filename(f)

        # Coerce types
        df[TIMESTAMP_COL] = parse_datetime_series(df[TIMESTAMP_COL])
        df[KWH_COL] = pd.to_numeric(df[KWH_COL], errors="coerce")

        # Drop invalid rows
        before = len(df)
        df = df.dropna(subset=[TIMESTAMP_COL, KWH_COL, BUILDING_COL])
        dropped = before - len(df)
        if dropped > 0:
            logs.append(f"[INFO] Dropped {dropped} invalid rows in {f.name}")

        # Add to OOP manager
        for _, row in df.iterrows():
            b = manager.get_or_create(str(row[BUILDING_COL]))
            b.add_reading(MeterReading(row[TIMESTAMP_COL], row[KWH_COL]))

    merged = manager.to_dataframe()
    if merged.empty:
        logs.append("[WARN] No valid data loaded.")
        return merged, logs

    merged = merged.sort_values(by=[BUILDING_COL, TIMESTAMP_COL]).reset_index(drop=True)
    return merged, logs

# -----------------------------
# Task 2: Aggregation functions
# -----------------------------
def calculate_daily_totals(df: pd.DataFrame) -> pd.DataFrame:
    g = (df.set_index(TIMESTAMP_COL)
           .groupby(BUILDING_COL)[KWH_COL]
           .resample("D")
           .sum()
           .rename("kwh_daily")
           .reset_index())
    return g

def calculate_weekly_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    g = (df.set_index(TIMESTAMP_COL)
           .groupby(BUILDING_COL)[KWH_COL]
           .resample("W")
           .sum()
           .rename("kwh_weekly")
           .reset_index())
    return g

def building_wise_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (df.groupby(BUILDING_COL)[KWH_COL]
                 .agg(total="sum", mean="mean", min="min", max="max", count="count")
                 .reset_index())
    return summary

def compute_peak_load(df: pd.DataFrame) -> Tuple[Optional[pd.Timestamp], Optional[str], Optional[float]]:
    if df.empty:
        return None, None, None
    idx = df[KWH_COL].idxmax()
    row = df.loc[idx]
    return row[TIMESTAMP_COL], row[BUILDING_COL], row[KWH_COL]

# -----------------------------
# Task 4: Visualization
# -----------------------------
def create_dashboard_plot(df: pd.DataFrame, daily: pd.DataFrame, weekly: pd.DataFrame, output_path: Path):
    if df.empty:
        print("[WARN] No data to plot.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax1 = axes[0, 0]  # Trend line
    ax2 = axes[0, 1]  # Weekly bar
    ax3 = axes[1, 0]  # Scatter peak-hour
    ax4 = axes[1, 1]  # Empty or text

    # 1) Trend line: daily consumption over time for all buildings
    for bld, g in daily.groupby(BUILDING_COL):
        ax1.plot(g[TIMESTAMP_COL], g["kwh_daily"], label=bld, linewidth=1.8)
    ax1.set_title("Daily Consumption Trend")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("kWh (Daily)")
    ax1.legend(loc="best", fontsize=8)
    ax1.grid(True, alpha=0.3)

    # 2) Bar chart: average weekly usage across buildings
    avg_weekly = weekly.groupby(BUILDING_COL)["kwh_weekly"].mean().sort_values(ascending=False)
    ax2.bar(avg_weekly.index, avg_weekly.values, color="#4C78A8")
    ax2.set_title("Average Weekly Usage by Building")
    ax2.set_ylabel("kWh (Weekly Avg)")
    ax2.set_xticklabels(avg_weekly.index, rotation=30, ha="right")

    # 3) Scatter: peak-hour consumption vs. time/building (use top N points)
    top_n = df.nlargest(300, KWH_COL)  # cap to keep scatter readable
    colors = {b: c for b, c in zip(df[BUILDING_COL].unique(), plt.cm.tab20.colors)}
    ax3.scatter(top_n[TIMESTAMP_COL], top_n[KWH_COL],
                c=top_n[BUILDING_COL].map(colors), s=18, alpha=0.7)
    ax3.set_title("Peak Readings Scatter")
    ax3.set_xlabel("Timestamp")
    ax3.set_ylabel("kWh (Reading)")
    ax3.grid(True, alpha=0.3)

    # 4) Text panel with quick stats
    total_kwh = df[KWH_COL].sum()
    bld_totals = df.groupby(BUILDING_COL)[KWH_COL].sum().sort_values(ascending=False)
    top_bld = bld_totals.index[0] if not bld_totals.empty else "N/A"
    top_bld_val = bld_totals.iloc[0] if not bld_totals.empty else 0.0
    peak_time, peak_building, peak_val = compute_peak_load(df)
    text_lines = [
        "Executive Snapshot",
        f"Total Campus Consumption: {total_kwh:,.2f} kWh",
        f"Highest-Consuming Building: {top_bld} ({top_bld_val:,.2f} kWh)",
        f"Peak Reading: {peak_val:,.2f} kWh at {peak_time} ({peak_building})",
    ]
    ax4.axis("off")
    ax4.text(0.02, 0.98, "
".join(text_lines), va="top", ha="left", fontsize=11)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

# -----------------------------
# Task 5: Persistence & summary
# -----------------------------
def write_outputs(df_clean: pd.DataFrame,
                  summary_df: pd.DataFrame,
                  daily: pd.DataFrame,
                  weekly: pd.DataFrame,
                  logs: List[str]):
    ensure_output_dir()
    df_clean.to_csv(OUTPUT_DIR / "cleaned_energy_data.csv", index=False)
    summary_df.to_csv(OUTPUT_DIR / "building_summary.csv", index=False)
    daily.to_csv(OUTPUT_DIR / "daily_totals.csv", index=False)
    weekly.to_csv(OUTPUT_DIR / "weekly_totals.csv", index=False)

    total_campus = df_clean[KWH_COL].sum()
    bld_totals = df_clean.groupby(BUILDING_COL)[KWH_COL].sum().sort_values(ascending=False)
    highest_bld = bld_totals.index[0] if not bld_totals.empty else "N/A"
    highest_val = bld_totals.iloc[0] if not bld_totals.empty else 0.0
    peak_time, peak_building, peak_val = compute_peak_load(df_clean)

    # Trend hints
    daily_total_all = (df_clean.set_index(TIMESTAMP_COL)[KWH_COL]
                       .resample("D").sum().dropna())
    weekly_total_all = (df_clean.set_index(TIMESTAMP_COL)[KWH_COL]
                        .resample("W").sum().dropna())

    daily_trend = "increasing" if daily_total_all.diff().mean() > 0 else "decreasing"
    weekly_trend = "increasing" if weekly_total_all.diff().mean() > 0 else "decreasing"

    summary_lines = [
        "Campus Energy Executive Summary",
        "--------------------------------",
        f"Total campus consumption: {total_campus:,.2f} kWh",
        f"Highest-consuming building: {highest_bld} ({highest_val:,.2f} kWh)",
        f"Peak load time: {peak_time} at {peak_val:,.2f} kWh ({peak_building})",
        f"Overall daily trend: {daily_trend}",
        f"Overall weekly trend: {weekly_trend}",
        "",
        "Ingestion & Validation Logs:",
        *logs
    ]

    with open(OUTPUT_DIR / "summary.txt", "w", encoding="utf-8") as f:
        f.write("
".join(summary_lines))

# -----------------------------
# Main pipeline
# -----------------------------
def main():
    try:
        df, logs = load_and_merge_data(DATA_DIR)
        if df.empty:
            print("[ERROR] No valid data to process. Check ./data files and column names.")
            ensure_output_dir()
            with open(OUTPUT_DIR / "summary.txt", "w", encoding="utf-8") as f:
                f.write("No valid data to process.
")
                f.write("
".join(logs))
            return

        # Aggregations
        daily = calculate_daily_totals(df)
        weekly = calculate_weekly_aggregates(df)
        summary_df = building_wise_summary(df)

        # Visualization
        ensure_output_dir()
        create_dashboard_plot(
            df,
            daily,
            weekly,
            OUTPUT_DIR / "dashboard.png"
        )

        # Persistence
        write_outputs(df, summary_df, daily, weekly, logs)

        # Optional console print
        print("Processing complete.")
        print(f"Saved outputs in: {OUTPUT_DIR.resolve()}")

    except Exception as e:
        print("[FATAL] An unexpected error occurred:", e, file=sys.stderr)
        traceback.print_exc()

if _name_ == "_main_":
    main()
