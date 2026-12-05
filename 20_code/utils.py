import argparse
from pathlib import Path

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
