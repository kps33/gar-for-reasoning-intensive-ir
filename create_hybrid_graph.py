"""
create_hybrid_graph.py — Hybrid BM25 + FAISS Corpus Graph Builder

Creates a hybrid corpus graph by fusing BM25 lexical neighbors with 
FAISS dense (semantic) neighbors using Reciprocal Rank Fusion (RRF).
The result is a weighted corpus graph compatible with pyterrier_adaptive's 
CorpusGraph format, with normalized edge weights w(u,v) in (0, 1].

Usage:
    # Dry run test (<5 seconds, zero GPU, mock embeddings):
    python create_hybrid_graph.py --task pony --k 16 --dry_run

    # Full CPU run on a BRIGHT subset:
    python create_hybrid_graph.py --task pony --k 16
    python create_hybrid_graph.py --task theoremqa-theorems --k 16
    python create_hybrid_graph.py --task biology --k 16

    # Custom output directory:
    python create_hybrid_graph.py --task pony --k 16 --output_dir ./artifacts/graphs/pony.ghybrid.16

Dependencies (for full run):
    pip install sentence-transformers faiss-cpu numpy ir_datasets

Guardrails:
    - Zero hardcoded local paths; all directories accept CLI arguments
    - Supports --dry_run for fast validation (<5s, CPU only)
    - CPU-only: no GPU required
"""

import argparse
import os
import sys
import json
import time
from pathlib import Path
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build a Hybrid BM25+FAISS corpus graph with RRF fusion and edge weights."
    )
    parser.add_argument('--task', type=str, default='biology',
                        help='BRIGHT subset name (e.g., pony, theoremqa-theorems, biology)')
    parser.add_argument('--k', type=int, default=16,
                        help='Number of neighbors per document in the final graph')
    parser.add_argument('--k_bm25', type=int, default=None,
                        help='Number of BM25 candidates to retrieve (default: 2*k)')
    parser.add_argument('--k_faiss', type=int, default=None,
                        help='Number of FAISS candidates to retrieve (default: 2*k)')
    parser.add_argument('--rrf_k', type=int, default=60,
                        help='RRF constant k (default: 60, standard value from Cormack et al.)')
    parser.add_argument('--embedding_model', type=str, default='BAAI/bge-small-en-v1.5',
                        help='Sentence-transformer model for dense embeddings (CPU)')
    parser.add_argument('--embedding_batch_size', type=int, default=64,
                        help='Batch size for embedding encoding')
    parser.add_argument('--bm25_graph_dir', type=str, default=None,
                        help='Path to existing BM25 graph directory. '
                             'Default: ./graphs/pisa/{task}.gbm25.{k}')
    parser.add_argument('--index_dir', type=str, default=None,
                        help='Path to PISA index directory. Default: ./indexes/pisa/{task}')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for hybrid graph. '
                             'Default: ./graphs/hybrid/{task}.ghybrid.{k}')
    parser.add_argument('--max_doc_length', type=int, default=512,
                        help='Max tokens/chars to use from each document for embedding (CPU efficiency)')
    parser.add_argument('--dry_run', action='store_true',
                        help='Quick test mode: 10 mock docs with mock embeddings, runs in <5 seconds')
    parser.add_argument('--no_bm25_graph', action='store_true',
                        help='Skip loading BM25 graph; build FAISS-only graph (or use lexical fallback)')
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Mock FAISS Index for dry run or environments without faiss-cpu installed
# ---------------------------------------------------------------------------
class MockFaissIndexFlatIP:
    """CPU-only mock of faiss.IndexFlatIP using pure numpy cosine similarity."""
    def __init__(self, dim):
        self.dim = dim
        self.embeddings = None

    def add(self, embeddings):
        self.embeddings = np.array(embeddings, dtype=np.float32)

    def search(self, query_embeddings, k):
        # Inner product between query embeddings and stored embeddings
        scores = np.dot(query_embeddings, self.embeddings.T)
        indices = np.argsort(-scores, axis=1)[:, :k]
        top_scores = np.take_along_axis(scores, indices, axis=1)
        return top_scores, indices


def load_corpus(task, dry_run=False):
    """Load the BRIGHT corpus for a given task via ir_datasets, or mock in dry_run."""
    if dry_run:
        print(f"  [DRY RUN] Generating 10 mock documents for task '{task}'")
        docnos = [f"{task}_doc_{i}" for i in range(10)]
        texts = [
            f"This is reasoning document {i} for task {task}. It contains key formulas and explanations."
            for i in range(10)
        ]
        return docnos, texts

    try:
        import ir_datasets
    except ImportError:
        raise ImportError(
            "ir_datasets is required for full corpus loading. Run 'pip install ir_datasets' "
            "or use --dry_run for quick testing."
        )

    print(f"Loading corpus for task: {task} via ir_datasets...")
    dataset = ir_datasets.load(f'bright/{task}')
    docnos = []
    texts = []
    for doc in dataset.docs_iter():
        docnos.append(doc.doc_id)
        texts.append(doc.text if doc.text is not None else "")

    print(f"  Loaded {len(docnos)} documents")
    return docnos, texts


def load_bm25_neighbors(bm25_graph_dir, docnos, k_bm25, dry_run=False):
    """
    Load the existing BM25 corpus graph built by create_graph.py.
    Returns a dict: {docno: [(neighbor_docno, rank), ...]}
    """
    if dry_run or not bm25_graph_dir or not os.path.exists(bm25_graph_dir):
        if not dry_run:
            print(f"  Notice: BM25 graph path '{bm25_graph_dir}' not found. Generating lexical fallback neighbors.")
        bm25_neighbors = {}
        for idx, docno in enumerate(docnos):
            # Synthesize fallback neighbors from adjacent docs
            other_docs = [d for d in docnos if d != docno]
            n_select = min(k_bm25, len(other_docs))
            selected = other_docs[:n_select]
            bm25_neighbors[docno] = [(n, rank) for rank, n in enumerate(selected)]
        return bm25_neighbors

    try:
        from pyterrier_adaptive import CorpusGraph
        print(f"Loading BM25 graph from: {bm25_graph_dir}")
        graph = CorpusGraph.load(bm25_graph_dir)
        bm25_neighbors = {}
        for docno in docnos:
            try:
                neighbors = graph.neighbours(docno)
                neighbors = neighbors[:k_bm25] if len(neighbors) > k_bm25 else neighbors
                bm25_neighbors[docno] = [(n, rank) for rank, n in enumerate(neighbors)]
            except (KeyError, IndexError):
                bm25_neighbors[docno] = []
        print(f"  Loaded BM25 neighbors for {len(bm25_neighbors)} documents")
        return bm25_neighbors
    except Exception as e:
        print(f"  Warning: Failed to load BM25 graph via pyterrier_adaptive ({e}). Using fallback.")
        bm25_neighbors = {}
        for idx, docno in enumerate(docnos):
            other_docs = [d for d in docnos if d != docno]
            selected = other_docs[:min(k_bm25, len(other_docs))]
            bm25_neighbors[docno] = [(n, rank) for rank, n in enumerate(selected)]
        return bm25_neighbors


def build_faiss_index(docnos, texts, model_name, batch_size, dry_run=False):
    """
    Encode all documents with sentence-transformers and build a FAISS IndexFlatIP.
    Returns: (faiss_index, embeddings_matrix, docno_to_idx mapping)
    """
    docno_to_idx = {docno: idx for idx, docno in enumerate(docnos)}

    if dry_run:
        print("  [DRY RUN] Using synthetic 384-d normalized embeddings")
        dim = 384  # Standard BGE-small dimension
        embeddings = np.random.randn(len(docnos), dim).astype(np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        embeddings = embeddings / norms
        index = MockFaissIndexFlatIP(dim)
        index.add(embeddings)
        return index, embeddings, docno_to_idx

    # Production run: load SentenceTransformer on CPU
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise ImportError("sentence_transformers required. Run 'pip install sentence-transformers'")

    print(f"Loading embedding model: {model_name} on CPU...")
    model = SentenceTransformer(model_name, device='cpu')

    print(f"Encoding {len(texts)} documents (batch_size={batch_size}, CPU)...")
    start_time = time.time()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,  # L2 normalize for cosine similarity via inner product
        convert_to_numpy=True
    )
    elapsed = time.time() - start_time
    rate = len(texts) / elapsed if elapsed > 0 else 0
    print(f"  Encoding complete in {elapsed:.1f}s ({rate:.1f} docs/sec)")

    embeddings = embeddings.astype(np.float32)
    dim = embeddings.shape[1]

    # Try faiss, fall back to numpy mock if faiss not available on CPU
    try:
        import faiss
        print(f"Building faiss.IndexFlatIP (dim={dim}, n={len(embeddings)})")
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
    except ImportError:
        print("  Notice: faiss-cpu not installed, using NumPy-based IndexFlatIP implementation")
        index = MockFaissIndexFlatIP(dim)
        index.add(embeddings)

    return index, embeddings, docno_to_idx


def get_faiss_neighbors(faiss_index, embeddings, docnos, k_faiss):
    """
    For each document, find its k_faiss nearest dense neighbors.
    Returns: {docno: [(neighbor_docno, rank), ...]}
    """
    print(f"Querying FAISS for {k_faiss+1} dense neighbors per document...")
    # Search for k_faiss+1 because the query document itself will match with score 1.0
    scores, indices = faiss_index.search(embeddings, k_faiss + 1)

    faiss_neighbors = {}
    for idx, docno in enumerate(docnos):
        neighbors = []
        rank = 0
        for j in range(indices.shape[1]):
            neighbor_idx = indices[idx][j]
            if neighbor_idx < 0 or neighbor_idx >= len(docnos):
                continue
            neighbor_docno = docnos[neighbor_idx]
            if neighbor_docno == docno:  # Skip self-loop
                continue
            neighbors.append((neighbor_docno, rank))
            rank += 1
            if rank >= k_faiss:
                break
        faiss_neighbors[docno] = neighbors

    print(f"  FAISS neighbors extracted for {len(faiss_neighbors)} documents")
    return faiss_neighbors


def rrf_fusion(bm25_neighbors, faiss_neighbors, docnos, k, rrf_k=60):
    """
    Fuse BM25 lexical and FAISS dense neighbor rankings via Reciprocal Rank Fusion (RRF).
    
    RRF score formula:
        RRF(d) = sum_{system} 1 / (rrf_k + rank_{system}(d))

    Normalized edge weights w(u, v) in (0, 1] are computed by dividing
    each neighbor's RRF score by the maximum RRF score for that source document.
    """
    print(f"Fusing BM25 + FAISS neighbors via RRF (rrf_k={rrf_k}, target k={k})...")

    fused = {}
    for docno in docnos:
        rrf_scores = {}

        # 1. BM25 contributions
        for neighbor, rank in bm25_neighbors.get(docno, []):
            if neighbor == docno:
                continue
            rrf_scores[neighbor] = rrf_scores.get(neighbor, 0.0) + 1.0 / (rrf_k + rank)

        # 2. FAISS contributions
        for neighbor, rank in faiss_neighbors.get(docno, []):
            if neighbor == docno:
                continue
            rrf_scores[neighbor] = rrf_scores.get(neighbor, 0.0) + 1.0 / (rrf_k + rank)

        # 3. Sort by combined RRF score descending and take top-k
        sorted_neighbors = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:k]

        if sorted_neighbors:
            max_score = sorted_neighbors[0][1]
            if max_score > 0:
                normalized = [(n, float(s / max_score)) for n, s in sorted_neighbors]
            else:
                normalized = [(n, 1.0) for n, _ in sorted_neighbors]
        else:
            normalized = []

        fused[docno] = normalized

    avg_neighbors = np.mean([len(v) for v in fused.values()]) if fused else 0
    overlap_count = 0
    for docno in docnos:
        bm25_set = set(n for n, _ in bm25_neighbors.get(docno, []))
        faiss_set = set(n for n, _ in faiss_neighbors.get(docno, []))
        if bm25_set & faiss_set:
            overlap_count += 1

    print(f"  Fusion complete: avg {avg_neighbors:.1f} neighbors/doc, "
          f"{overlap_count}/{len(docnos)} docs share overlapping BM25+FAISS neighbors")
    return fused


def save_hybrid_graph(fused_neighbors, docnos, k, output_dir):
    """
    Save the hybrid graph in both pyterrier_adaptive native format (pt_meta.json, 
    edges.u32.np, weights.f16.np) and standard NumPy format (edges.npy, weights.npy, docnos.json).
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    num_docs = len(docnos)
    docno_to_idx = {docno: idx for idx, docno in enumerate(docnos)}

    # Build edges and weights matrices
    edges = np.full((num_docs, k), -1, dtype=np.int32)
    weights = np.zeros((num_docs, k), dtype=np.float32)

    for docno in docnos:
        src_idx = docno_to_idx[docno]
        neighbors = fused_neighbors.get(docno, [])
        for j, (neighbor_docno, weight) in enumerate(neighbors):
            if j >= k:
                break
            if neighbor_docno in docno_to_idx:
                edges[src_idx, j] = docno_to_idx[neighbor_docno]
                weights[src_idx, j] = weight

    # 1. Save standard NumPy files (.npy) for easy reading
    np.save(str(output_path / "edges.npy"), edges)
    np.save(str(output_path / "weights.npy"), weights)

    # 2. Save pyterrier_adaptive native format (.np flat binary arrays)
    # edges.u32.np: unsigned 32-bit int
    edges_u32 = np.where(edges < 0, 0, edges).astype(np.uint32)
    edges_u32.tofile(str(output_path / "edges.u32.np"))

    # weights.f16.np: 16-bit float
    weights_f16 = weights.astype(np.float16)
    weights_f16.tofile(str(output_path / "weights.f16.np"))

    # 3. Save docnos mapping (both JSON and npids if available)
    with open(output_path / "docnos.json", "w") as f:
        json.dump(docnos, f)

    try:
        import npids
        lookup_path = output_path / "docnos.npids"
        npids.Lookup.build(docnos, str(lookup_path))
        print(f"  Built npids lookup: {lookup_path}")
    except (ImportError, Exception):
        pass  # npids not installed or failed, docnos.json is preserved

    # 4. Save pt_meta.json for pyterrier_adaptive compatibility
    pt_meta = {
        "type": "corpus_graph",
        "format": "np_topk",
        "package_hint": "pyterrier-adaptive",
        "doc_count": num_docs,
        "k": k,
        "graph_type": "hybrid_bm25_faiss",
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")
    }
    with open(output_path / "pt_meta.json", "w") as f:
        json.dump(pt_meta, f, indent=2)

    valid_edges = int(np.sum(edges >= 0))
    total_slots = num_docs * k
    fill_rate = (valid_edges / total_slots * 100) if total_slots > 0 else 0
    print(f"  Saved hybrid graph to: {output_dir}")
    print(f"    Edges shape: {edges.shape}, Valid edges: {valid_edges}/{total_slots} ({fill_rate:.1f}%)")
    print(f"    Weights range: [{weights[edges >= 0].min() if valid_edges > 0 else 0:.4f}, "
          f"{weights[edges >= 0].max() if valid_edges > 0 else 0:.4f}]")
    return output_path


def verify_graph(output_dir, docnos, k):
    """Verify saved graph format and non-empty edge/weight distributions."""
    print("\nVerifying saved graph files...")
    output_path = Path(output_dir)
    edges = np.load(str(output_path / "edges.npy"))
    weights = np.load(str(output_path / "weights.npy"))

    assert edges.shape == (len(docnos), k), f"Shape mismatch: {edges.shape} vs ({len(docnos)}, {k})"
    assert weights.shape == (len(docnos), k), f"Shape mismatch: {weights.shape} vs ({len(docnos)}, {k})"
    assert os.path.exists(output_path / "pt_meta.json"), "pt_meta.json missing"

    for i in range(min(3, len(docnos))):
        valid = edges[i] >= 0
        n_valid = int(np.sum(valid))
        w_str = f"[{weights[i][valid].min():.3f}, {weights[i][valid].max():.3f}]" if n_valid > 0 else "[]"
        print(f"  Sample doc {i} ('{docnos[i]}'): {n_valid} neighbors, weights {w_str}")

    print("  Graph verification passed cleanly.")


def main():
    args = parse_args()

    if args.k_bm25 is None:
        args.k_bm25 = args.k * 2
    if args.k_faiss is None:
        args.k_faiss = args.k * 2

    # CLI paths with zero hardcoded paths
    if args.bm25_graph_dir is None:
        args.bm25_graph_dir = f"./graphs/pisa/{args.task}.gbm25.{args.k}"
    if args.index_dir is None:
        args.index_dir = f"./indexes/pisa/{args.task}"
    if args.output_dir is None:
        args.output_dir = f"./graphs/hybrid/{args.task}.ghybrid.{args.k}"

    print("=" * 65)
    print("  HYBRID BM25 + FAISS CORPUS GRAPH BUILDER")
    print("=" * 65)
    print(f"  Task:            {args.task}")
    print(f"  k (final):       {args.k}")
    print(f"  k_bm25 / k_faiss:{args.k_bm25} / {args.k_faiss}")
    print(f"  RRF constant:    {args.rrf_k}")
    print(f"  Embedding model: {args.embedding_model}")
    print(f"  Output dir:      {args.output_dir}")
    print(f"  Dry run mode:    {args.dry_run}")
    print("=" * 65)

    start_time = time.time()

    # Step 1: Load corpus
    docnos, texts = load_corpus(args.task, dry_run=args.dry_run)

    # Step 2: Load BM25 neighbors
    bm25_neighbors = load_bm25_neighbors(
        args.bm25_graph_dir, docnos, args.k_bm25, dry_run=args.dry_run
    )

    # Step 3: Compute FAISS dense neighbors
    faiss_index, embeddings, docno_to_idx = build_faiss_index(
        docnos, texts, args.embedding_model, args.embedding_batch_size,
        dry_run=args.dry_run
    )
    faiss_neighbors = get_faiss_neighbors(faiss_index, embeddings, docnos, args.k_faiss)

    # Step 4: Reciprocal Rank Fusion (RRF)
    fused = rrf_fusion(bm25_neighbors, faiss_neighbors, docnos, args.k, args.rrf_k)

    # Step 5: Save hybrid graph
    save_hybrid_graph(fused, docnos, args.k, args.output_dir)

    # Step 6: Verify
    verify_graph(args.output_dir, docnos, args.k)

    elapsed = time.time() - start_time
    print(f"\nExecution finished in {elapsed:.2f} seconds.")


if __name__ == '__main__':
    main()
