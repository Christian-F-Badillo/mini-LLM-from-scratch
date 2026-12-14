# Mini LLM en español desde cero

Mini LLM es un proyecto educativo para construir, entrenar y probar componentes fundamentales de un modelo de lenguaje en español.

Incluye un tokenizador BPE byte-level con patrones similares a GPT, embeddings SGNS inspirados en Word2Vec y un transformer causal con atención, RMSNorm y feed-forward SiLU.

> El proyecto está en desarrollo y contiene cuadernos experimentales. Los checkpoints incluidos permiten explorar los resultados, pero no representan un modelo de producción.

## Componentes

- **Tokenización:** `src/core/tokenizer.py` implementa un tokenizador BPE con 256 bytes base, vocabulario configurable, tokens especiales y serialización JSON.
- **Embeddings:** `src/core/wordvec.py` implementa Skip-Gram con Negative Sampling (SGNS), submuestreo, ventana dinámica y búsqueda de analogías.
- **Transformer:** `src/core/transformer.py` implementa atención causal multi-cabeza, bloques pre-normalizados, RMSNorm y salida autoregresiva.
- **Datos:** `src/datasets/` descarga y convierte corpus públicos de español desde Hugging Face.
- **Experimentación:** `src/` y `notebooks/` contienen los cuadernos de limpieza, entrenamiento y generación.
- **Pesos:** `models/` contiene checkpoints entrenados y modelos de embeddings.

## Arquitectura del modelo

La configuración predeterminada de `MiniTransformer` usa:

| Parámetro | Valor |
|---|---:|
| Tamaño de vocabulario | 8192 |
| Contexto máximo | 512 tokens |
| Dimensión del modelo | 256 |
| Cabezas de atención | 8 |
| Bloques Transformer | 6 |
| Dimensión FFN | 1024 |
| Dropout | 0.1 |

El modelo comparte los pesos del embedding de entrada y la cabeza de lenguaje mediante `tie_weights=True`.

## Requisitos

- Python 3.12 o posterior
- `uv`
- Dependencias indicadas en `pyproject.toml`
- Opcional: Hugging Face CLI y token para scripts que accedan a datasets privados o con límites

## Instalación

```bash
git clone https://github.com/Christian-F-Badillo/mini-LLM-from-scratch.git
cd mini-LLM-from-scratch
uv sync
```

Para abrir Jupyter Lab:

```bash
uv run jupyter lab
```

## Flujo de trabajo

El pipeline completo se puede ejecutar mediante los cuadernos en `src/` y `notebooks/`:

1. Descargar los corpus con los scripts de `src/datasets/`.
2. Limpiar y combinar los datos.
3. Entrenar el tokenizador con `train_tokenizer.ipynb`.
4. Generar los archivos binarios de entrenamiento con `merge_and_split_data.ipynb`.
5. Entrenar el transformer con `micro-transformer.ipynb`.
6. Probar generación con `Testing Model.ipynb`.

Los cuadernos son experimentales y pueden contener rutas o configuraciones específicas del autor. Revisa sus rutas antes de ejecutarlos en otro equipo.

### Descargar datos

Los datos se obtienen desde Hugging Face y no se incluyen en el repositorio:

```bash
uv run python src/datasets/fetch_data.py
uv run python src/datasets/get_new_data.py
```

Algunos scripts pueden requerir:

```bash
export HUGGINFACE_TOKEN="tu_token"
```

## Uso básico

### Tokenizador

```python
from src.core.tokenizer import Tokenizer

tokenizer = Tokenizer()
tokenizer.train("Hola mundo. Este es un ejemplo en español.", target_vocab_size=1024)

ids = tokenizer.encode("Hola mundo")
texto = tokenizer.decode(ids)

print(ids)
print(texto)
```

Si ya existe un tokenizador serializado:

```python
tokenizer = Tokenizer.load("data/tokens/tokens.json")
```

### Transformer

```python
import torch

from src.core.transformer import MiniTransformer, MiniTransformerConfig

config = MiniTransformerConfig(
    vocab_size=8192,
    max_seq_len=512,
    d_model=256,
    n_heads=8,
    n_layers=6,
)

model = MiniTransformer(config)
input_ids = torch.randint(0, config.vocab_size, (1, 64))
logits, loss = model(input_ids)

print(logits.shape)
```

### Embeddings

```python
from src.core.tokenizer import Tokenizer
from src.core.wordvec import Word2VecSGNS

tokenizer = Tokenizer.load("data/tokens/tokens.json")
word2vec = Word2VecSGNS(
    tokenizer=tokenizer,
    embedding_dim=96,
    window_size=4,
    epochs=12,
)

word2vec.fit("Texto de ejemplo en español.")
print(word2vec.most_similar("ejemplo", top_k=5))
```

## Estructura del repositorio

```text
mini-LLM-from-scratch/
├── src/
│   ├── core/
│   │   ├── tokenizer.py
│   │   ├── transformer.py
│   │   └── wordvec.py
│   ├── datasets/
│   │   ├── fetch_books.py
│   │   ├── fetch_data.py
│   │   ├── get_new_data.py
│   │   └── make_dataset.py
│   └── *.ipynb
├── notebooks/
│   └── train_word_embeddings.ipynb
├── models/
├── pyproject.toml
└── uv.lock
```

Los datos procesados se generan localmente en `data/` y están excluidos mediante `.gitignore`.

## Checkpoints

El repositorio incluye checkpoints entrenados en `models/`:

- `best_mini_transformer.pt`: checkpoint base del transformer.
- `best_finetuned_mini_transformer.pt`: checkpoint ajustado en datos adicionales.
- `w2v_sgns_12epochs.pt`: embeddings SGNS entrenados durante 12 épocas.
- Los tres checkpoints `best_v2_mini_transformer_*_epoch.pt` usan Git LFS.

Para obtener los archivos reales desde Git LFS:

```bash
git lfs install
git lfs pull
```
