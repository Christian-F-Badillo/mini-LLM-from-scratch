from pathlib import Path
from typing import Final

import pandas as pd

BASE_DIR = Path(__name__).resolve().parents[0]
DATA_DIR = BASE_DIR / "data" / "raw"

SPLITS_FILOSOFIA = {
    "train": "data/train-00000-of-00001.parquet",
    "test": "data/test-00000-of-00001.parquet",
}

SPLITS_BORGES = {"train": "data/train.csv", "test": "data/test.csv"}


URLS_PARQUET: Final[dict[str, str]] = {
    "filosofia_train": "hf://datasets/ecastera/filosofia-es/"
    + SPLITS_FILOSOFIA["train"],
    "filosofia_test": "hf://datasets/ecastera/filosofia-es/" + SPLITS_FILOSOFIA["test"],
    "chistes": "hf://datasets/mrm8488/CHISTES_spanish_jokes/data/train-00000-of-00001-b70fa6139e8c3f32.parquet",
}

URLS_CSV: Final[dict[str, str]] = {
    "qa": "hf://datasets/alivi/QASpanish/dataset.csv",
    "poemas_train": "hf://datasets/adleme94/borges/" + SPLITS_BORGES["train"],
    "poemas_test": "hf://datasets/adleme94/borges/" + SPLITS_BORGES["test"],
}

URLS_JSON: Final[dict[str, str]] = {
    "Tesis_Chile": "hf://datasets/vgaraujov/thesis-chile/thesis-chile.json"
}


def get_and_save_datasets(urls: list[dict[str, str]], out_dir: Path) -> None:

    out_dir.mkdir(exist_ok=True)

    for dict_url in urls:
        for dataset in dict_url:
            extension: str = dict_url[dataset].split(".")[-1]
            filename = out_dir / f"{dataset}.parquet"

            match extension:
                case "csv":
                    df = pd.read_csv(dict_url[dataset])
                    df.to_parquet(filename)

                case "parquet":
                    df = pd.read_parquet(dict_url[dataset])
                    df.to_parquet(filename)

                case "json":
                    df = pd.read_json(dict_url[dataset], lines=True)
                    df.to_parquet(filename)

                case _:
                    raise ValueError(f"Extension .{extension} not supported.")

            print(f"Data saved at {filename}")


def main() -> None:

    URLS = [URLS_CSV, URLS_JSON, URLS_PARQUET]
    get_and_save_datasets(urls=URLS, out_dir=DATA_DIR)


if __name__ == "__main__":
    main()
