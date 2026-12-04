#!/usr/bin/env python3
"""
Build a compact USDA FoodData Central (FDC) table for the RAG retriever.

Input : one or more FDC CSV downloads from https://fdc.nal.usda.gov/download-datasets,
        either the .zip file itself or the folder you unzipped it into, e.g.
          - FNDDS 2021-2023 (CSV)   -> foods "as eaten", incl. mixed dishes such as
                                       "Potato, mashed, from fresh, made with milk, with gravy"
          - SR Legacy (CSV)         -> ~7,800 generic foods
          - Foundation Foods (CSV)  -> fewer foods, very detailed
        Each must contain food.csv and food_nutrient.csv (sub-folders are searched).
Output: fdc_index.csv with one row per food and the values per 100 g:
          fdc_id, data_type, description, energy_kcal, carbohydrates_g, protein_g, fat_g, energy_source

Usage
    python build_fdc_index.py FoodData_Central_survey_food_csv_2024-10-31.zip
    python build_fdc_index.py fndds_folder sr_legacy_folder --check-csv food_categories.csv
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

# FDC nutrient ids (nutrient.csv -> id). Fallbacks are tried in order.
ENERGY_IDS = [1008, 2047, 2048]      # Energy (kcal); Atwater General; Atwater Specific
PROTEIN_IDS = [1003]                 # Protein
FAT_IDS = [1004, 1085]               # Total lipid (fat); Total fat (NLEA)
CARB_IDS = [1005, 1050]              # Carbohydrate, by difference; by summation
ALL_IDS = set(ENERGY_IDS + PROTEIN_IDS + FAT_IDS + CARB_IDS)

# Some downloads store the legacy nutrient *number* (208, 203, ...) or their own ids in food_nutrient.csv.
# These are mapped onto the FDC ids above (by number, and by name+unit via nutrient.csv when present).
NBR_TO_ID = {208: 1008, 957: 2047, 958: 2048, 203: 1003, 204: 1004, 298: 1085, 205: 1005}
NAME_TO_ID = {
    ("energy", "kcal"): 1008,
    ("energy (atwater general factors)", "kcal"): 2047,
    ("energy (atwater specific factors)", "kcal"): 2048,
    ("protein", "g"): 1003,
    ("total lipid (fat)", "g"): 1004,
    ("total fat (nlea)", "g"): 1085,
    ("carbohydrate, by difference", "g"): 1005,
    ("carbohydrate, by summation", "g"): 1050,
}

DEFAULT_TYPES = {"sr_legacy_food", "foundation_food", "survey_fndds_food"}  # branded foods excluded (huge, noisy)


class Source:
    """An FDC download given as a folder or as the .zip file itself."""

    def __init__(self, path: str):
        self.path = Path(path)
        if not self.path.exists():
            here = sorted(p.name for p in Path(".").iterdir()
                          if p.suffix == ".zip" or "fooddata" in p.name.lower() or "fndds" in p.name.lower())
            sys.exit(f"'{path}' does not exist (looked in {Path('.').resolve()}).\n"
                     f"FDC-looking files/folders here: {here or 'none'}\n"
                     "Pass the .zip you downloaded, or the folder that unzip created (check with: ls).")
        self.zip = zipfile.ZipFile(self.path) if zipfile.is_zipfile(self.path) else None

    def open(self, name: str, optional: bool = False):
        if self.zip:
            hits = sorted(m for m in self.zip.namelist() if m == name or m.endswith("/" + name))
            if hits:
                return self.zip.open(hits[0])
            found = [m for m in self.zip.namelist() if m.endswith(".csv")]
        else:
            hits = sorted(self.path.rglob(name))
            if hits:
                return hits[0]
            found = [str(p.relative_to(self.path)) for p in self.path.rglob("*.csv")]
        if optional:
            return None
        sys.exit(f"{name} not found in {self.path}.\nCSV files that are there: {found[:15] or 'none'}"
                 + ("" if found else "\n(Is this the CSV download, and fully unzipped? Try passing the .zip directly.)"))


def first_available(row: pd.Series, ids: list[int]):
    for i in ids:
        v = row.get(i)
        if pd.notna(v):
            return float(v), i
    return None, None


def nutrient_aliases(src: Source) -> dict[int, int]:
    """Map every nutrient_id code that may appear in food_nutrient.csv onto the FDC ids used here."""
    alias = {i: i for i in ALL_IDS} | dict(NBR_TO_ID)
    f = src.open("nutrient.csv", optional=True)
    if f is None:
        return alias
    nut = pd.read_csv(f, dtype=str)
    cols = {c.lower(): c for c in nut.columns}
    for _, r in nut.iterrows():
        nid = pd.to_numeric(r.get(cols.get("id", "id")), errors="coerce")
        if pd.isna(nid):
            continue
        nid = int(nid)
        name = str(r.get(cols.get("name", "name"), "")).strip().lower()
        unit = str(r.get(cols.get("unit_name", "unit_name"), "")).strip().lower()
        nbr = pd.to_numeric(r.get(cols.get("nutrient_nbr", "nutrient_nbr")), errors="coerce")
        if (name, unit) in NAME_TO_ID:
            alias[nid] = NAME_TO_ID[(name, unit)]
        elif pd.notna(nbr) and float(nbr).is_integer() and int(nbr) in NBR_TO_ID:
            alias[nid] = NBR_TO_ID[int(nbr)]
    return alias


def load_source(src: Source, types: set[str] | None) -> pd.DataFrame:
    food = pd.read_csv(src.open("food.csv"), usecols=["fdc_id", "data_type", "description"])
    food["fdc_id"] = pd.to_numeric(food["fdc_id"], errors="coerce").astype("Int64")
    food = food.dropna(subset=["fdc_id"])
    print(f"{src.path}: food.csv has {len(food):,} foods ({', '.join(sorted(food['data_type'].unique()))})")
    if types:
        food = food[food["data_type"].isin(types)]
    ids = set(food["fdc_id"].astype(int))
    alias = nutrient_aliases(src)

    parts, n_rows, n_id_match, id_counts = [], 0, 0, pd.Series(dtype="int64")
    reader = pd.read_csv(src.open("food_nutrient.csv"), chunksize=1_000_000, low_memory=False, dtype=str)
    for chunk in reader:
        missing_cols = {"fdc_id", "nutrient_id", "amount"} - set(chunk.columns)
        if missing_cols:
            sys.exit(f"food_nutrient.csv in {src.path} has columns {list(chunk.columns)} - expected fdc_id, nutrient_id, amount")
        fdc = pd.to_numeric(chunk["fdc_id"], errors="coerce")
        nid = pd.to_numeric(chunk["nutrient_id"], errors="coerce")
        n_rows += len(chunk)
        in_food = fdc.isin(ids)
        n_id_match += int(in_food.sum())
        id_counts = id_counts.add(nid[in_food].value_counts(), fill_value=0)
        canon = nid.map(alias)
        keep = in_food & canon.notna()
        parts.append(pd.DataFrame({"fdc_id": fdc[keep].astype(int), "nutrient_id": canon[keep].astype(int),
                                   "amount": pd.to_numeric(chunk.loc[keep, "amount"], errors="coerce")}))
    nut = pd.concat(parts) if parts else pd.DataFrame(columns=["fdc_id", "nutrient_id", "amount"])
    if nut.empty:
        top = ", ".join(f"{int(k)} ({int(v)}x)" for k, v in id_counts.sort_values(ascending=False).head(15).items())
        print(f"  ! no energy/macronutrient values found for these foods in {src.path}\n"
              f"    food_nutrient.csv rows: {n_rows:,}; rows whose fdc_id is in food.csv: {n_id_match:,}\n"
              f"    most common nutrient_id values for those foods: {top or 'none'}\n"
              "    -> please send these lines so the nutrient mapping can be adjusted")
        return pd.DataFrame()
    wide = nut.pivot_table(index="fdc_id", columns="nutrient_id", values="amount", aggfunc="first")

    rows = []
    for fdc_id, r in wide.iterrows():
        protein, _ = first_available(r, PROTEIN_IDS)
        fat, _ = first_available(r, FAT_IDS)
        carbs, _ = first_available(r, CARB_IDS)
        energy, eid = first_available(r, ENERGY_IDS)
        source = f"nutrient_{eid}" if eid else None
        if energy is None and None not in (protein, fat, carbs):
            energy, source = 4 * carbs + 4 * protein + 9 * fat, "computed_4_4_9"
        rows.append({"fdc_id": int(fdc_id), "energy_kcal": energy, "carbohydrates_g": carbs,
                     "protein_g": protein, "fat_g": fat, "energy_source": source})
    food["fdc_id"] = food["fdc_id"].astype(int)
    df = food.merge(pd.DataFrame(rows), on="fdc_id", how="inner")
    print(f"  -> {len(df):,} foods with nutrient values kept")
    return df


def check_categories(index: pd.DataFrame, csv_path: str) -> None:
    """Report which FDC IDs from the categories CSV (column containing 'FDC') are in the index."""
    text = Path(csv_path).read_text(encoding="utf-8-sig")
    lines = [l for l in text.splitlines() if l.strip()]
    delim = max([";", ",", "\t"], key=lines[0].count)  # ties: ; before , before tab
    rows = list(csv.reader(io.StringIO("\n".join(lines)), delimiter=delim))
    header = [re.sub(r"[^a-z]", "", h.lower()) for h in rows[0]]
    col = next((i for i, h in enumerate(header) if "fdc" in h), None)
    if col is None:
        print(f"{csv_path}: no FDC ID column found, skipping check")
        return
    ids = {}
    for r in rows[1:]:
        if col < len(r) and re.fullmatch(r"\s*\d+\s*", r[col]):
            ids[int(r[col])] = r[1].strip() if len(r) > 1 else ""
    have = set(index["fdc_id"])
    missing = {i: f for i, f in ids.items() if i not in have}
    print(f"Check {csv_path}: {len(ids) - len(missing)}/{len(ids)} FDC IDs are in the index")
    for i, f in list(missing.items())[:20]:
        print(f"  missing {i}  ({f})")
    if missing:
        print("  -> add the FDC release these IDs come from (FDC IDs like 27xxxxx are usually FNDDS 2021-2023)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", help="FDC CSV download(s): .zip file or unzipped folder")
    ap.add_argument("--out", default="fdc_index.csv")
    ap.add_argument("--types", nargs="*", default=sorted(DEFAULT_TYPES),
                    help="FDC data_type values to keep (add 'branded_food' to include branded products)")
    ap.add_argument("--check-csv", help="categories CSV with an 'FDC ID' column to check coverage against")
    args = ap.parse_args()

    frames = [load_source(Source(s), set(args.types) if args.types else None) for s in args.sources]
    frames = [f for f in frames if not f.empty]
    if not frames:
        sys.exit("No foods with nutrient values found - nothing written.")
    df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["fdc_id"])
    for c in ["energy_kcal", "carbohydrates_g", "protein_g", "fat_g"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").round(2)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} foods to {args.out}")
    if args.check_csv:
        check_categories(df, args.check_csv)


if __name__ == "__main__":
    main()
