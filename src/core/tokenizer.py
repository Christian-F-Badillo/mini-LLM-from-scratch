import heapq
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Optional, Pattern, Union

import regex as re

# Spanish version
GPT_SPLIT_REGEX = re.compile(
    r"\s?\p{L}+|\s?\p{N}{1,3}|\s?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


class Node:
    __slots__ = ("token_id", "prev", "next", "is_deleted")

    def __init__(self, token_id: int):
        self.token_id: int = token_id
        self.prev: Optional["Node"] = None
        self.next: Optional["Node"] = None
        self.is_deleted: bool = False


class Tokenizer:
    def __init__(self, pattern: Optional[Pattern] = None):
        self.pattern: Pattern = pattern if pattern else GPT_SPLIT_REGEX
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.merges: dict[tuple[int, int], int] = {}
        self.special_tokens: dict[str, int] = {}
        self.inverse_special_tokens: dict[int, str] = {}
        self._cached_encode_chunk = lru_cache(maxsize=65536)(
            self._encode_chunk_uncached
        )

    @property
    def vocab_size(self) -> int:
        return len(set(self.vocab.keys()) | set(self.inverse_special_tokens.keys()))

    def register_special_tokens(self, tokens: list[str]) -> None:
        for token in tokens:
            if token not in self.special_tokens:
                current_max = max(
                    max(self.vocab.keys(), default=-1),
                    max(self.inverse_special_tokens.keys(), default=-1),
                )
                new_id = current_max + 1
                self.special_tokens[token] = new_id
                self.inverse_special_tokens[new_id] = token
                self.vocab[new_id] = token.encode("utf-8")

    def train(
        self,
        text: str,
        target_vocab_size: int = 1024,
        min_freq: int = 2,
        verbose: bool = True,
    ) -> None:
        min_required = 256 + len(self.special_tokens)
        if target_vocab_size <= min_required:
            raise ValueError(
                f"target_vocab_size ({target_vocab_size}) debe ser mayor que "
                f"el mínimo requerido ({min_required} = 256 bytes base + {len(self.special_tokens)} tokens especiales)."
            )

        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges.clear()

        if self.special_tokens:
            special_pattern = (
                "("
                + "|".join(
                    re.escape(k)
                    for k in sorted(self.special_tokens.keys(), key=len, reverse=True)
                )
                + ")"
            )
            text_segments = re.split(special_pattern, text)
        else:
            text_segments = [text]

        chunks: list[str] = []
        for segment in text_segments:
            if not segment or segment in self.special_tokens:
                continue
            chunks.extend(self.pattern.findall(segment))

        merge_id_start = 256
        num_merges = target_vocab_size - 256 - len(self.special_tokens)

        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        inverted_index: dict[tuple[int, int], set[Node]] = defaultdict(set)
        total_initial_tokens = 0

        for chunk in chunks:
            raw_bytes = list(chunk.encode("utf-8"))
            if not raw_bytes:
                continue
            total_initial_tokens += len(raw_bytes)

            nodes = [Node(b) for b in raw_bytes]
            for i in range(len(nodes) - 1):
                nodes[i].next = nodes[i + 1]
                nodes[i + 1].prev = nodes[i]
                pair = (nodes[i].token_id, nodes[i + 1].token_id)
                pair_counts[pair] += 1
                inverted_index[pair].add(nodes[i])

        heap = [(-count, pair) for pair, count in pair_counts.items()]
        heapq.heapify(heap)

        if verbose:
            print(f"Initial Tokens (bytes): {total_initial_tokens:,}")
            print(
                f"Merges planificados: {num_merges} (IDs de {merge_id_start} a {merge_id_start + num_merges - 1})"
            )
            if self.special_tokens:
                print(
                    f"Tokens especiales reservados al final: {len(self.special_tokens)} "
                    f"(IDs de {merge_id_start + num_merges} a {target_vocab_size - 1})"
                )

        for step in range(num_merges):
            best_pair = None

            while heap:
                neg_count, pair = heapq.heappop(heap)
                count = pair_counts.get(pair, 0)
                if -neg_count == count and count >= min_freq:
                    best_pair = pair
                    break

            if best_pair is None:
                if verbose:
                    print(
                        f"Detenido en el paso {step}: no se encontraron pares con min_freq >= {min_freq}."
                    )
                break

            new_id = merge_id_start + step
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            occurrences = list(inverted_index.get(best_pair, set()))

            for node_a in occurrences:
                node_b = node_a.next
                if (
                    node_a.is_deleted
                    or node_b is None
                    or node_b.is_deleted
                    or (node_a.token_id, node_b.token_id) != best_pair
                ):
                    continue

                prev_node = node_a.prev
                next_node = node_b.next

                if prev_node:
                    p = (prev_node.token_id, node_a.token_id)
                    pair_counts[p] -= 1
                    inverted_index[p].discard(prev_node)
                if next_node:
                    p = (node_b.token_id, next_node.token_id)
                    pair_counts[p] -= 1
                    inverted_index[p].discard(node_b)

                node_a.token_id = new_id
                node_b.is_deleted = True
                node_a.next = next_node
                if next_node:
                    next_node.prev = node_a

                if prev_node:
                    p = (prev_node.token_id, node_a.token_id)
                    pair_counts[p] += 1
                    inverted_index[p].add(prev_node)
                    heapq.heappush(heap, (-pair_counts[p], p))

                if next_node:
                    p = (node_a.token_id, next_node.token_id)
                    pair_counts[p] += 1
                    inverted_index[p].add(node_a)
                    heapq.heappush(heap, (-pair_counts[p], p))

            pair_counts[best_pair] = 0
            inverted_index.pop(best_pair, None)

            if verbose and ((step + 1) % 50 == 0 or step == 0):
                token_repr = self.vocab[new_id].decode("utf-8", errors="replace")
                print(
                    f"Merge {step + 1:4d} | ID {new_id:5d} ({count:5d}x) -> {repr(token_repr)}"
                )

        next_id = max(self.vocab.keys()) + 1
        tokens_list = list(self.special_tokens.keys())
        self.special_tokens.clear()
        self.inverse_special_tokens.clear()

        for token in tokens_list:
            self.special_tokens[token] = next_id
            self.inverse_special_tokens[next_id] = token
            self.vocab[next_id] = token.encode("utf-8")
            next_id += 1

        if verbose:
            print(f"Entrenamiento completo. Total de tokens: {self.vocab_size}.\n")

    def _encode_chunk_uncached(self, chunk_bytes: bytes) -> tuple[int, ...]:
        ids = list(chunk_bytes)
        while len(ids) >= 2:
            pairs = list(zip(ids[:-1], ids[1:]))
            pair_candidates = {p: self.merges[p] for p in pairs if p in self.merges}
            if not pair_candidates:
                break
            best_pair = min(pair_candidates, key=pair_candidates.get)

            new_ids = []
            i = 0
            n = len(ids)
            p0, p1 = best_pair
            new_id = self.merges[best_pair]
            while i < n:
                if i < n - 1 and ids[i] == p0 and ids[i + 1] == p1:
                    new_ids.append(new_id)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids
        return tuple(ids)

    def _encode_chunk(self, chunk_bytes: bytes) -> list[int]:
        ids = list(chunk_bytes)
        while len(ids) >= 2:
            pairs = list(zip(ids[:-1], ids[1:]))
            pair_candidates = {p: self.merges[p] for p in pairs if p in self.merges}
            if not pair_candidates:
                break
            best_pair = min(pair_candidates, key=pair_candidates.get)

            new_ids = []
            i = 0
            n = len(ids)
            p0, p1 = best_pair
            new_id = self.merges[best_pair]
            while i < n:
                if i < n - 1 and ids[i] == p0 and ids[i + 1] == p1:
                    new_ids.append(new_id)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids
        return ids

    def encode(self, text: str) -> list[int]:
        if not text:
            return []

        if self.special_tokens:
            special_pattern = (
                "("
                + "|".join(
                    re.escape(k)
                    for k in sorted(self.special_tokens.keys(), key=len, reverse=True)
                )
                + ")"
            )
            splits = re.split(special_pattern, text)
        else:
            splits = [text]

        encoded_ids: list[int] = []
        for part in splits:
            if not part:
                continue
            if part in self.special_tokens:
                encoded_ids.append(self.special_tokens[part])
            else:
                chunks = self.pattern.findall(part)
                for chunk in chunks:
                    encoded_ids.extend(self._cached_encode_chunk(chunk.encode("utf-8")))
        return encoded_ids

    def decode(self, ids: list[int]) -> str:
        byte_chunks: list[bytes] = []
        for idx in ids:
            if idx in self.inverse_special_tokens:
                byte_chunks.append(self.inverse_special_tokens[idx].encode("utf-8"))
            elif idx in self.vocab:
                byte_chunks.append(self.vocab[idx])
            else:
                raise KeyError(f"Token ID no reconocido: {idx}")
        return b"".join(byte_chunks).decode("utf-8", errors="replace")

    def encode_word(self, word: str) -> list[int]:
        clean_word = word.strip()
        if not clean_word:
            return []

        tokens_with_space = self.encode(" " + clean_word)
        tokens_raw = self.encode(clean_word)

        if len(tokens_with_space) <= len(tokens_raw):
            return tokens_with_space
        return tokens_raw

    def save(self, filepath: Union[str, Path]) -> None:
        path = Path(filepath)

        # Asegurar inclusión ordenada en el vocabulario serializado
        vocab_to_save = dict(self.vocab)
        for token, idx in self.special_tokens.items():
            vocab_to_save[idx] = token.encode("utf-8")

        # Serializar con las llaves ordenadas numéricamente
        sorted_vocab = {
            str(idx): vocab_to_save[idx].hex() for idx in sorted(vocab_to_save.keys())
        }

        data = {
            "version": "1.0",
            "vocab_size": self.vocab_size,
            "vocab": sorted_vocab,
            "merges": {f"{p[0]},{p[1]}": new_id for p, new_id in self.merges.items()},
            "special_tokens": self.special_tokens,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "Tokenizer":
        path = Path(filepath)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        tok = cls()
        tok.vocab = {
            int(idx): bytes.fromhex(val_hex) for idx, val_hex in data["vocab"].items()
        }
        tok.merges = {
            (int(k.split(",")[0]), int(k.split(",")[1])): v
            for k, v in data["merges"].items()
        }
        tok.special_tokens = data.get("special_tokens", {})
        tok.inverse_special_tokens = {v: k for k, v in tok.special_tokens.items()}
        return tok
