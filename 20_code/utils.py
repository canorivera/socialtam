import argparse
from pathlib import Path
import csv 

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

def read_rows(path, newline="", encoding="utf-8"):
    with open(path, newline=newline, encoding=encoding) as file:
        reader = csv.reader(file)
        next(reader)
        for row in reader:
            yield row
