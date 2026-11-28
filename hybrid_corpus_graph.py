"""
hybrid_corpus_graph.py — Weighted Corpus Graph for Hybrid BM25+FAISS

A drop-in replacement and wrapper for pyterrier_adaptive.CorpusGraph that supports
edge weights w(u,v) in (0, 1].

Supports:
  1. Standard GAR interface:
       graph.neighbours(docid) -> list of neighbor docnos
  2. Edge-weighted GAR interface:
       graph.neighbours_weighted(docid) -> (list of neighbor docnos, numpy array of weights)
  3. Reading both flat binary (.np) and NumPy array (.npy) formats.
  4. Reading docnos from docnos.npids, docnos.json, or docnos.txt.

Usage:
    from hybrid_corpus_graph import WeightedCorpusGraph
    graph = WeightedCorpusGraph.load("./graphs/hybrid/pony.ghybrid.16")
    neighbors = graph.neighbours("doc_1")
    neighbors, weights = graph.neighbours_weighted("doc_1")
"""

import os
import json
from pathlib import Path
import numpy as np


class WeightedCorpusGraph:
    """
    Weighted Corpus Graph supporting both binary (.np) and NumPy (.npy) formats.
    """
    def __init__(self, path, k=None):
        self.path = Path(path)
        self._k = k

        # 1. Load metadata if available
        meta_file = self.path / "pt_meta.json"
        if not meta_file.exists():
            meta_file = self.path / "meta.json"
        self.meta = {}
        if meta_file.exists():
            try:
                with open(meta_file, "r") as f:
                    self.meta = json.load(f)
            except Exception:
                pass

        # Determine doc_count and k from metadata
        doc_count = self.meta.get("doc_count", None)
        k_meta = self.meta.get("k", None)
        if self._k is None and k_meta is not None:
            self._k = k_meta

        # 2. Load docnos lookup
        self.docnos = self._load_docnos()
        if doc_count is None:
            doc_count = len(self.docnos)

        # 3. Load edges matrix
        self._edges = self._load_edges(doc_count, self._k)

        # 4. Load weights matrix (optional)
        self._weights = self._load_weights(doc_count, self._k)
        self._has_weights = (self._weights is not None)

        # 5. Build fast docno -> docid mapping
        self._docno_to_id = {docno: idx for idx, docno in enumerate(self.docnos)}

    def _load_docnos(self):
        """Load docnos list from docnos.json, docnos.npids, or docnos.txt."""
        json_path = self.path / "docnos.json"
        if json_path.exists():
            with open(json_path, "r") as f:
                return json.load(f)

        npids_path = self.path / "docnos.npids"
        if npids_path.exists():
            try:
                import npids
                lookup = npids.Lookup(str(npids_path))
                return [lookup[i] for i in range(len(lookup))]
            except Exception:
                pass

        txt_path = self.path / "docnos.txt"
        if txt_path.exists():
            with open(txt_path, "r", encoding="utf-8") as f:
                return [line.strip() for line in f if line.strip()]

        return []

    def _load_edges(self, doc_count, k):
        """Load edges matrix from edges.npy or edges.u32.np."""
        npy_path = self.path / "edges.npy"
        if npy_path.exists():
            return np.load(str(npy_path), mmap_mode='r')

        np_path = self.path / "edges.u32.np"
        if np_path.exists() and doc_count and k:
            arr = np.memmap(str(np_path), dtype=np.uint32, mode='r', shape=(doc_count, k))
            return arr

        raise FileNotFoundError(f"Could not find valid edges file in {self.path}")

    def _load_weights(self, doc_count, k):
        """Load weights matrix from weights.npy or weights.f16.np."""
        npy_path = self.path / "weights.npy"
        if npy_path.exists():
            return np.load(str(npy_path), mmap_mode='r')

        np_path = self.path / "weights.f16.np"
        if np_path.exists() and doc_count and k:
            arr = np.memmap(str(np_path), dtype=np.float16, mode='r', shape=(doc_count, k))
            return arr

        return None

    @classmethod
    def load(cls, path, k=None):
        return cls(path, k=k)

    @property
    def k(self):
        if self._k is not None:
            return self._k
        return self._edges.shape[1]

    def _resolve_to_id(self, docid):
        """Resolve docno string or int to internal integer row index."""
        if isinstance(docid, (int, np.integer)):
            return int(docid)
        if isinstance(docid, str):
            if docid in self._docno_to_id:
                return self._docno_to_id[docid]
            raise KeyError(f"Docno '{docid}' not found in corpus graph vocabulary")
        raise TypeError(f"Unsupported docid type: {type(docid)}")

    def _resolve_to_docno(self, internal_id):
        """Resolve internal integer ID to external string docno."""
        idx = int(internal_id)
        if 0 <= idx < len(self.docnos):
            return self.docnos[idx]
        return str(idx)

    def neighbours(self, docid):
        """Standard CorpusGraph interface: returns list of neighbor docnos."""
        row_idx = self._resolve_to_id(docid)
        k = self._k if self._k is not None else self._edges.shape[1]
        edge_row = self._edges[row_idx, :k]

        valid_edges = edge_row[edge_row >= 0]
        return [self._resolve_to_docno(int(nid)) for nid in valid_edges]

    def neighbours_weighted(self, docid):
        """
        Extended interface: returns (neighbor_docnos, weights).
        w(u, v) is in (0, 1].
        """
        row_idx = self._resolve_to_id(docid)
        k = self._k if self._k is not None else self._edges.shape[1]
        edge_row = self._edges[row_idx, :k]

        valid_mask = (edge_row >= 0)
        valid_edges = edge_row[valid_mask]
        docnos = [self._resolve_to_docno(int(nid)) for nid in valid_edges]

        if self._has_weights and self._weights is not None:
            weight_row = self._weights[row_idx, :k]
            w = np.array(weight_row[valid_mask], dtype=np.float32)
        else:
            w = np.ones(len(valid_edges), dtype=np.float32)

        return docnos, w

    def __repr__(self):
        status = "weighted" if self._has_weights else "unweighted"
        return f"WeightedCorpusGraph('{self.path}', docs={len(self.docnos)}, k={self.k}, {status})"

    def __len__(self):
        return len(self.docnos)
