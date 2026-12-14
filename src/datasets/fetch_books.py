import os
from pathlib import Path

import polars as pl
from huggingface_hub import HfFileSystem, hf_hub_download, login

BASE_DIR = Path(__name__).resolve().parents[0]
DATA_DIR = BASE_DIR / "data" / "raw"
FILE_OUTPUT = DATA_DIR / "spanish_books_sample.parquet"

REPO_ID = "jorgeortizfuentes/spanish_books"

login(token=os.getenv("HUGGINFACE_TOKEN"))

if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    fs = HfFileSystem()

    files = fs.glob(f"datasets/{REPO_ID}/data/*.parquet")
    print(f"Particiones disponibles: {len(files)}")

    first_full_path = files[0]
    print(f"Partición seleccionada: {first_full_path}")

    relative_path = first_full_path.replace(f"datasets/{REPO_ID}/", "")

    print(f"Descargando únicamente la primera partición (~300 MB)...")
    cached_file_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=relative_path,
        repo_type="dataset",
    )
    print(f"Partición descargada en caché local: {cached_file_path}")

    df_sample = pl.read_parquet(cached_file_path).head(120)

    print(f"Filas recuperadas: {len(df_sample):,}")
    print(f"Tamaño en memoria: {df_sample.estimated_size() / (1024**2):.2f} MB")

    df_sample.write_parquet(FILE_OUTPUT)
    print(f"Guardado exitosamente en: {FILE_OUTPUT}")
