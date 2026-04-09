"""
src/data_loader.py

Loads EPA dynamometer drive cycle .txt files.

File format (EPA standard):
    Line 1 : description text  (skipped)
    Line 2 : headers — "Test Time, secs    Target Speed, mph"  (skipped)
    Line 3+: tab-separated data — time(s)  speed(mph)

Supported cycles:
    UDDS  — Urban Dynamometer Driving Schedule (city, 1372 s)
    HWFET — Highway Fuel Economy Test (highway, 765 s)
    US06  — Supplemental FTP, aggressive driving (600 s)
"""

import pandas as pd
from pathlib import Path

CYCLES = {
    "udds" : "udds.txt",
    "hwfet": "hwfet.txt",
    "us06" : "us06.txt",
}

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_cycle(cycle_name: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """
    Load a single EPA drive cycle file.

    Parameters
    ----------
    cycle_name : str
        One of 'udds', 'hwfet', 'us06'

    Returns
    -------
    pd.DataFrame with columns:
        time_s     — elapsed time in seconds
        speed_mph  — target speed in mph
        speed_kmh  — speed converted to km/h
        cycle      — cycle name label
    """
    cycle_name = cycle_name.lower()
    if cycle_name not in CYCLES:
        raise ValueError(f"Unknown cycle '{cycle_name}'. Choose from: {list(CYCLES)}")

    filepath = data_dir / CYCLES[cycle_name]
    if not filepath.exists():
        raise FileNotFoundError(
            f"Could not find '{filepath}'.\n"
            f"Download from: https://www.epa.gov/vehicle-and-fuel-emissions-testing/"
            f"dynamometer-drive-schedules\n"
            f"Place it in: {data_dir}"
        )

    # Skip line 1 (description) and line 2 (headers)
    df = pd.read_csv(
        filepath,
        sep="\t",
        skiprows=2,
        header=None,
        names=["time_s", "speed_mph"],
    )

    # Drop any non-numeric trailing rows (sometimes EPA files have notes at end)
    df = df[pd.to_numeric(df["time_s"], errors="coerce").notna()]
    df = df.astype({"time_s": float, "speed_mph": float})
    df = df.reset_index(drop=True)

    df["speed_kmh"] = df["speed_mph"] * 1.60934
    df["cycle"]     = cycle_name

    return df


def load_all_cycles(data_dir: Path = DATA_DIR) -> dict:
    """Load all three cycles. Returns {'udds': df, 'hwfet': df, 'us06': df}"""
    return {name: load_cycle(name, data_dir) for name in CYCLES}


def summarise_cycles(cycles: dict) -> pd.DataFrame:
    """Returns a summary table — useful for README and sanity checking."""
    rows = []
    for name, df in cycles.items():
        rows.append({
            "Cycle"           : name.upper(),
            "Duration (s)"    : int(df["time_s"].max()),
            "Max speed (km/h)": round(df["speed_kmh"].max(), 1),
            "Avg speed (km/h)": round(df["speed_kmh"].mean(), 1),
            "Data points"     : len(df),
        })
    return pd.DataFrame(rows)
