"""Rank every distinct placed key using the packaged offline model."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from .scoring import load_model, read_files, read_tape, score_day, write_csv


def predict(root: Path, output: Path) -> None:
    files = read_files(root)
    paths = [root / "features" / f"{key}.parquet" for key in files["file_id"]]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise ValueError(f"Missing {len(missing)} feature files, starting with {missing[0]}")
    if output.resolve() in {p.resolve() for p in [root / "files.parquet", *paths]}:
        raise ValueError("Output would overwrite an input file")
    model = load_model()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        temp = Path(staging) / "predictions.csv"
        with temp.open("w", encoding="utf-8", newline="") as stream:
            for index, row in enumerate(files.iter_rows(named=True)):
                ranked = score_day(read_tape(root, row), row, model)
                write_csv(ranked, stream, header=index == 0)
        temp.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        predict(args.input, args.output)
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        parser.error(str(exc))
