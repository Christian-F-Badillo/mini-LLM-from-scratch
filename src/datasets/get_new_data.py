from pathlib import Path
from typing import Final

import pandas as pd

BASE_DIR: Final[Path] = Path(__name__).resolve().parents[0]
DATA_DIR: Final[Path] = BASE_DIR / "data" / "raw"

SPLITS_MENTOR: Final[dict[str, str]] = {
    "train": "train.jsonl",
    "validation": "validation.jsonl",
    "test": "test.jsonl",
}

URLS_PARQUET = {
    "ms_marco_es_500k": "hf://datasets/dariolopez/ms-marco-es-500k/data/train-00000-of-00001-b43dcb3f294afd8e.parquet",
    "dolly_15k": "hf://datasets/argilla/databricks-dolly-15k-curated-multilingual/data/es-00000-of-00001-53219c9a687a3a48.parquet",
}

URLS_JSON = {
    "mentor_train": "hf://datasets/projecte-aina/MentorES/" + SPLITS_MENTOR["train"],
    "mentor_test": "hf://datasets/projecte-aina/MentorES/" + SPLITS_MENTOR["test"],
    "mentor_val": "hf://datasets/projecte-aina/MentorES/" + SPLITS_MENTOR["validation"],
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

                case "json" | "jsonl":
                    df = pd.read_json(dict_url[dataset], lines=True)
                    df.to_parquet(filename)

                case _:
                    raise ValueError(f"Extension .{extension} not supported.")

            print(f"Data saved at {filename}")


def main() -> None:

    URLS = [URLS_JSON, URLS_PARQUET]
    get_and_save_datasets(urls=URLS, out_dir=DATA_DIR)


if __name__ == "__main__":
    main()
