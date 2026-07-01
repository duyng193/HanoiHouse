import re

import pandas as pd
from unidecode import unidecode


def _normalize_column(column):
    column = unidecode(str(column)).lower().strip().replace("/", "_")
    column = re.sub(r"[^a-z0-9_]+", "_", column)
    return re.sub(r"_+", "_", column).strip("_")


def _parse_number(value):
    if pd.isna(value):
        return None
    text = unidecode(str(value)).lower().replace(".", "").replace(",", ".")
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group(0)) if match else None


def _parse_price(value):
    if pd.isna(value):
        return None
    text = unidecode(str(value)).lower()
    if "d/m" in text:
        return None
    number = _parse_number(text)
    if number is None:
        return None
    return number * 1000 if "ty/m" in text else number


def preprocess(df):
    df = df.copy()
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    df.columns = [_normalize_column(column) for column in df.columns]
    df = df.rename(columns={"gia_m2": "gia_nha", "dai": "chieu_dai", "rong": "chieu_rong"})

    if "gia_nha" in df.columns and pd.api.types.is_numeric_dtype(df["gia_nha"]):
        return df.dropna().reset_index(drop=True)

    if "ngay" in df.columns and ("thang" not in df.columns or "nam" not in df.columns):
        date_parts = df["ngay"].astype(str).str.split("/")
        df.insert(0, "ngay_so", pd.to_numeric(date_parts.str[0], errors="coerce"))
        df.insert(1, "thang", pd.to_numeric(date_parts.str[1], errors="coerce"))
        df.insert(2, "nam", pd.to_numeric(date_parts.str[2], errors="coerce"))
        df = df.drop(columns=["ngay"]).rename(columns={"ngay_so": "ngay"})

    numeric_parsers = {
        "so_tang": _parse_number,
        "so_phong_ngu": _parse_number,
        "dien_tich": _parse_number,
        "chieu_dai": _parse_number,
        "chieu_rong": _parse_number,
        "gia_nha": _parse_price,
    }
    for column, parser in numeric_parsers.items():
        if column in df.columns:
            df[column] = df[column].map(parser)

    required = [column for column in ["dia_chi", "huyen", "xa", "gia_nha"] if column in df.columns]
    if required:
        df = df.dropna(subset=required)

    return df.dropna().reset_index(drop=True)
