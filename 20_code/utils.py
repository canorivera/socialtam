"""Utilities to load files, etc."""
import argparse
from pathlib import Path
import csv 
import unicodedata

def parse_cli_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_path",
        type=Path,
        required=True,
    )
    return parser.parse_args()

def get_csvs(cli_args):
    data_dir = cli_args.data_path
    return {path.stem: path for path in sorted(data_dir.glob("*.csv"))}

def read_rows(path, newline="", encoding="utf-8-sig"):
    with open(path, newline=newline, encoding=encoding) as file:
        for row in csv.DictReader(file):
            yield row

def normalize_string(text):
    text = unicodedata.normalize("NFD", text.lower().strip())
    text = "".join(c for c in text if c == "\u0303" or not unicodedata.combining(c))
    return unicodedata.normalize("NFC", text)