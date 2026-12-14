import math
from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.base import BaseEstimator, TransformerMixin
from torch.utils.data import DataLoader, TensorDataset


class _SGNSModule(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int):
        super().__init__()
        # Inicialización normal escalada
        self.w_target = nn.Parameter(
            torch.randn(vocab_size, embedding_dim) / math.sqrt(embedding_dim)
        )
        self.w_context = nn.Parameter(torch.zeros(vocab_size, embedding_dim))

    def forward(
        self, target_ids: torch.Tensor, context_ids: torch.Tensor, neg_ids: torch.Tensor
    ) -> torch.Tensor:
        v_target = self.w_target[target_ids]  # (B, d)
        v_context = self.w_context[context_ids]  # (B, d)
        v_neg = self.w_context[neg_ids]  # (B, K, d)

        # Par positivo
        pos_dot = torch.sum(v_target * v_context, dim=-1)
        pos_loss = F.logsigmoid(pos_dot)

        # Pares negativos
        neg_dot = torch.bmm(v_neg, v_target.unsqueeze(-1)).squeeze(-1)
        neg_loss = F.logsigmoid(-neg_dot).sum(dim=-1)

        return -(pos_loss + neg_loss).mean()

    def get_normalized_embeddings(self) -> torch.Tensor:
        # En SGNS estándar, w_target retiene la semántica referencial principal
        return F.normalize(self.w_target.data, p=2, dim=-1)


class Word2VecSGNS(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        tokenizer=None,
        embedding_dim: int = 96,
        window_size: int = 4,
        n_negatives: int = 5,
        epochs: int = 15,
        batch_size: int = 2048,
        lr: float = 0.01,
        subsample_threshold: float = 1e-3,
        device: Optional[str] = None,
        random_state: Optional[int] = None,
    ):
        self.tokenizer = tokenizer
        self.embedding_dim = embedding_dim
        self.window_size = window_size
        self.n_negatives = n_negatives
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.subsample_threshold = subsample_threshold
        self.device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.random_state = random_state

        self.model_: Optional[_SGNSModule] = None
        self.embeddings_: Optional[torch.Tensor] = None
        self.vocab_size_: int = 0
        self.noise_distribution_: Optional[torch.Tensor] = None

    def _subsample_tokens(self, token_ids: List[int]) -> List[int]:
        """Descarta probabilísticamente tokens ultra-frecuentes (de, la, que, etc.)."""
        counts = Counter(token_ids)
        total_tokens = len(token_ids)

        filtered = []
        for tid in token_ids:
            freq = counts[tid] / total_tokens
            p_keep = (math.sqrt(freq / self.subsample_threshold) + 1) * (
                self.subsample_threshold / freq
            )
            if np.random.rand() < p_keep:
                filtered.append(tid)
        return filtered

    def _extract_pairs(self, token_ids: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        targets, contexts = [], []
        n = len(token_ids)
        for i in range(n):
            target = token_ids[i]
            # Ventana dinámica aleatoria (reduce sesgo de distancia)
            curr_window = np.random.randint(1, self.window_size + 1)
            start = max(0, i - curr_window)
            end = min(n, i + curr_window + 1)
            for j in range(start, end):
                if i != j:
                    targets.append(target)
                    contexts.append(token_ids[j])
        return np.array(targets, dtype=np.int64), np.array(contexts, dtype=np.int64)

    def fit(self, X: Union[str, List[int]], y=None):
        if self.random_state is not None:
            torch.manual_seed(self.random_state)
            np.random.seed(self.random_state)

        if isinstance(X, str):
            token_ids = self.tokenizer.encode(X)
        elif isinstance(X, list):
            token_ids = X
        else:
            raise TypeError("Formato X no compatible.")

        self.vocab_size_ = (
            self.tokenizer.vocab_size if self.tokenizer else (max(token_ids) + 1)
        )

        # 1. Distribución unigrama a la 3/4 para muestreo negativo
        counts = Counter(token_ids)
        freq_array = np.zeros(self.vocab_size_, dtype=np.float32)
        for tid, cnt in counts.items():
            if tid < self.vocab_size_:
                freq_array[tid] = cnt

        # Evitar ceros y elevar a 0.75
        smooth_freq = np.power(freq_array, 0.75)
        if smooth_freq.sum() > 0:
            smooth_freq /= smooth_freq.sum()
        else:
            smooth_freq = np.ones(self.vocab_size_) / self.vocab_size_

        self.noise_distribution_ = torch.from_numpy(smooth_freq).to(self.device)

        # 2. Submuestreo previo a la extracción de pares
        print(f"Tokens antes del submuestreo: {len(token_ids):,}")
        subsampled_ids = self._subsample_tokens(token_ids)
        print(f"Tokens tras submuestreo:      {len(subsampled_ids):,}")

        # 3. Pares con ventana dinámica
        targets, contexts = self._extract_pairs(subsampled_ids)
        print(f"Total de pares generados:     {len(targets):,}")

        dataset = TensorDataset(torch.from_numpy(targets), torch.from_numpy(contexts))
        dataloader = DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True, drop_last=False
        )

        # 4. Modelo, optimizador y scheduler
        self.model_ = _SGNSModule(self.vocab_size_, self.embedding_dim).to(self.device)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.epochs, eta_min=1e-4
        )

        # 5. Bucle de optimización
        self.model_.train()
        for epoch in range(self.epochs):
            total_loss = 0.0
            for batch_targets, batch_contexts in dataloader:
                batch_targets = batch_targets.to(self.device)
                batch_contexts = batch_contexts.to(self.device)

                # Muestreo negativo proporcional a f(w)^0.75
                neg_samples = torch.multinomial(
                    self.noise_distribution_,
                    num_samples=batch_targets.size(0) * self.n_negatives,
                    replacement=True,
                ).view(batch_targets.size(0), self.n_negatives)

                optimizer.zero_grad()
                loss = self.model_(batch_targets, batch_contexts, neg_samples)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * batch_targets.size(0)

            scheduler.step()
            avg_loss = total_loss / len(targets)
            curr_lr = scheduler.get_last_lr()[0]
            print(
                f"[Word2VecSGNS] Época {epoch + 1:2d}/{self.epochs} | Pérdida: {avg_loss:.4f} | LR: {curr_lr:.5f}"
            )

        self.embeddings_ = self.model_.get_normalized_embeddings().detach().cpu()
        return self

    def _get_query_vector(self, word: str) -> Tuple[torch.Tensor, List[int]]:
        clean_word = word.strip()
        tokens = self.tokenizer.encode(" " + clean_word)
        raw_tokens = self.tokenizer.encode(clean_word)
        if not tokens or (len(raw_tokens) < len(tokens)):
            tokens = raw_tokens

        vecs = self.embeddings_[tokens]
        query_vec = F.normalize(vecs.mean(dim=0), p=2, dim=-1)
        return query_vec, tokens

    def most_similar(
        self,
        word: str,
        top_k: int = 5,
        min_char_len: int = 3,
        stopwords: Optional[set] = None,
    ) -> List[Tuple[str, float]]:
        if self.embeddings_ is None or self.tokenizer is None:
            raise RuntimeError("Ajusta el modelo con fit() antes de consultar.")

        query_vec, input_ids = self._get_query_vector(word)
        similarities = torch.mv(self.embeddings_, query_vec)

        # Excluir tokens de consulta y bytes base (0..255)
        for idx in input_ids:
            similarities[idx] = -float("inf")
        similarities[:256] = -float("inf")

        if stopwords is None:
            # Lista básica de partículas sintácticas para no ensuciar la salida
            stopwords = {
                " que",
                " de",
                " del",
                " la",
                " los",
                " las",
                " en",
                " y",
                " un",
                " una",
                " por",
                " para",
                " fue",
                " con",
            }

        scores, indices = torch.topk(similarities, k=top_k * 10)
        results = []
        for s, idx in zip(scores, indices):
            token_str = self.tokenizer.decode([idx.item()])
            clean = token_str.strip()

            # Filtros de calidad: longitud mínima y descartar partículas vacías
            if len(clean) >= min_char_len and token_str not in stopwords:
                results.append((token_str, round(s.item(), 4)))
                if len(results) == top_k:
                    break

        return results

    def analogy(
        self,
        word_a: str,
        word_b: str,
        word_c: str,
        top_k: int = 3,
        min_char_len: int = 3,
    ) -> List[Tuple[str, float]]:
        vec_a, ids_a = self._get_query_vector(word_a)
        vec_b, ids_b = self._get_query_vector(word_b)
        vec_c, ids_c = self._get_query_vector(word_c)

        target_vec = F.normalize(vec_b - vec_a + vec_c, p=2, dim=-1)
        similarities = torch.mv(self.embeddings_, target_vec)

        for idx in ids_a + ids_b + ids_c:
            similarities[idx] = -float("inf")
        similarities[:256] = -float("inf")

        scores, indices = torch.topk(similarities, k=top_k * 10)
        results = []
        for s, idx in zip(scores, indices):
            token_str = self.tokenizer.decode([idx.item()])
            if len(token_str.strip()) >= min_char_len:
                results.append((token_str, round(s.item(), 4)))
                if len(results) == top_k:
                    break

        return results

    def save(self, filepath: Union[str, Path]) -> None:
        """Serializa los hiperparámetros, pesos de PyTorch y embeddings calculados."""
        if self.model_ is None or self.embeddings_ is None:
            raise RuntimeError(
                "El modelo no ha sido entrenado. Ejecuta fit() antes de guardar."
            )

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "version": "1.0",
            "hyperparameters": {
                "embedding_dim": self.embedding_dim,
                "window_size": self.window_size,
                "n_negatives": self.n_negatives,
                "epochs": self.epochs,
                "batch_size": self.batch_size,
                "lr": self.lr,
                "subsample_threshold": self.subsample_threshold,
                "random_state": self.random_state,
            },
            "vocab_size": self.vocab_size_,
            "model_state_dict": self.model_.state_dict(),
            "embeddings": self.embeddings_,
            "noise_distribution": (
                self.noise_distribution_.cpu()
                if self.noise_distribution_ is not None
                else None
            ),
        }

        torch.save(checkpoint, path)
        print(f"[Word2VecSGNS] Modelo guardado exitosamente en: {path}")

    @classmethod
    def load(
        cls, filepath: Union[str, Path], tokenizer=None, device: Optional[str] = None
    ) -> "Word2VecSGNS":
        """Carga un modelo serializado restaurando arquitectura y pesos entrenados."""
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"No existe el archivo en: {path}")

        target_device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        checkpoint = torch.load(path, map_location=target_device)

        # 1. Reconstruir instancia con sus hiperparámetros originales
        params = checkpoint["hyperparameters"]
        instance = cls(
            tokenizer=tokenizer,
            embedding_dim=params["embedding_dim"],
            window_size=params["window_size"],
            n_negatives=params["n_negatives"],
            epochs=params["epochs"],
            batch_size=params["batch_size"],
            lr=params["lr"],
            subsample_threshold=params["subsample_threshold"],
            device=target_device,
            random_state=params["random_state"],
        )

        # 2. Restaurar variables de estado
        instance.vocab_size_ = checkpoint["vocab_size"]

        # 3. Reinstanciar módulo PyTorch y cargar state_dict
        instance.model_ = _SGNSModule(instance.vocab_size_, instance.embedding_dim).to(
            target_device
        )
        instance.model_.load_state_dict(checkpoint["model_state_dict"])
        instance.model_.eval()

        # 4. Restaurar matriz de embeddings normalizados y ruido
        instance.embeddings_ = checkpoint["embeddings"].to(target_device)
        if checkpoint.get("noise_distribution") is not None:
            instance.noise_distribution_ = checkpoint["noise_distribution"].to(
                target_device
            )

        print(
            f"[Word2VecSGNS] Modelo restaurado desde: {path} (Vocabulario: {instance.vocab_size_}, Dim: {instance.embedding_dim})"
        )
        return instance
