from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

BASE_DIR: Final[Path] = Path(__name__).resolve().parents[0]
DATA_DIR_SRC: Final[Path] = BASE_DIR / "data" / "raw"
OUT_DATA_DIR: Final[Path] = BASE_DIR / "data" / "processed"

FILENAMES: Final[list[str]] = [
    "chistes",
    "Tesis_Chile",
    "filosofia_test",
    "filosofia_train",
    "poemas_test",
    "poemas_train",
    "qa",
]

MAP_FILE_TO_CONTEXT = {
    "chistes": "chiste",
    "Tesis_Chile": "resumen",
    "filosofia_test": "formal",
    "filosofia_train": "formal",
    "poemas_test": "creativo",
    "poemas_train": "creativo",
    "qa": "pregunta",
}


def create_dataset(files_src: list[str], src_dir: Path, out_dir: Path) -> None:
    dfs = [pd.read_parquet(src_dir / (filename + ".parquet")) for filename in files_src]

    dataset_df = pd.DataFrame({"text": [], "context": []})  # Output df

    # Preprocessing
    dfs[1].columns = ["title", "text", "source"]
    dfs[4].columns = ["author", "text", "title"]
    dfs[5].columns = ["author", "text", "title"]
    dfs[6]["text"] = dfs[-1]["pregunta"] + " " + dfs[-1]["respuesta"]

    # Create dataset
    for i, dataset in enumerate(dfs):
        context = MAP_FILE_TO_CONTEXT[files_src[i]]

        temp_df = pd.DataFrame(
            {
                "text": dataset["text"].apply(
                    lambda x: (
                        f"<|contexto:{context}|>" + x + "<|fin|>" if len(x) > 30 else ""
                    )
                ),
                "context": np.repeat([context], dataset["text"].size),
            }
        )

        dataset_df = pd.concat([dataset_df, temp_df], ignore_index=True)

    out_dir.mkdir(exist_ok=True)

    dataset_df.to_csv(out_dir / "dataset.csv", index=False)


if __name__ == "__main__":
    create_dataset(files_src=FILENAMES, out_dir=OUT_DATA_DIR, src_dir=DATA_DIR_SRC)
