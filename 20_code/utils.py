import argparse
from pathlib import Path
import csv 

def parse_args():
    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--data_path",
        type=Path,
        required=True,
    )
    
    return parser.parse_args()

def get_csvs(cli_args = parse_args()):
    data_dir = cli_args.data_path
    return {path.stem: path for path in sorted(data_dir.glob("*.csv"))}

def read_rows(path):
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        next(reader)
        for row in reader:
            yield row

if __name__ == "__main__":
    print(get_csvs()['amistades'])