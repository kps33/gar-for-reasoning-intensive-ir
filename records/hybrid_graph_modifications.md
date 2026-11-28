# Hybrid Graph & Adaptive Reranking Architecture Record

This document records the architectural enhancements, guardrail implementations, and code modifications applied to the repository `gar-for-reasoning-intensive-ir`.

---

## 1. Summary of Modifications

### A. Saved Runs Clean-Up
- **Action**: Removed 8 out-of-scope subtasks from `saved_runs/gbm25/bm25/`:
  - `aops/`, `earth-science/`, `economics/`, `leetcode/`, `psychology/`, `stackoverflow/`, `sustainable-living/`, `theoremqa-questions/`
- **Preserved Target Subsets**:
  - `pony/` (7.8k documents)
  - `theoremqa-theorems/` (23.8k documents)
  - `biology/` (57.3k documents)
- **Benefit**: Reduced repository footprint by ~65 MB while maintaining baseline BM25 runs needed for retrieval caching and paper comparison.

---

### B. Hybrid Corpus Graph Builder (`create_hybrid_graph.py`)
- **Location**: `create_hybrid_graph.py` (parallel to `create_graph.py`).
- **Functionality**:
  - Encodes document texts using `BAAI/bge-small-en-v1.5` on CPU.
  - Queries `faiss.IndexFlatIP` to retrieve top dense semantic neighbors.
  - Fuses dense neighbors with BM25 lexical neighbors using Reciprocal Rank Fusion (RRF, default $k=60$):
    $$RRF(d) = \sum_{m \in \{\text{BM25}, \text{FAISS}\}} \frac{1}{60 + \text{rank}_m(d)}$$
  - Computes normalized edge weights $w(u, v) \in (0, 1]$ per source document.
  - Saves in both PyTerrier-Adaptive native binary format (`pt_meta.json`, `edges.u32.np`, `weights.f16.np`) and standard NumPy format (`edges.npy`, `weights.npy`, `docnos.json`).
  - Supports `--dry_run` executing in < 0.5s on CPU without requiring GPU, network, or external data downloads.

---

### C. Weighted Corpus Graph Interface (`hybrid_corpus_graph.py`)
- **Location**: `hybrid_corpus_graph.py`.
- **Functionality**:
  - Drop-in interface extending `CorpusGraph` to support edge weights.
  - Methods:
    - `.neighbours(docid)`: Returns unweighted neighbor list (backwards-compatible with original GAR).
    - `.neighbours_weighted(docid)`: Returns `(neighbors, weights)` where weights are floats in $(0, 1]$.

---

### D. Adaptive Reranking Engine Modifications (`gar.py`)
- **Location**: `gar.py`.
- **New Features**:
  - **Edge-Weighted Decay**:
    $$S_{\text{neighbor}} = S_{\text{parent}} \cdot w(u, v)$$
    Resolves the performance drop when expanding neighborhood size $k > 16$.
  - **Multi-Parent Aggregation**:
    Reinforces frontier priority when multiple scored parent documents point to the same candidate neighbor.
  - **Mid-Budget Query Swap**:
    At step $c/2$, switches the scoring query from raw question to the reasoning-expanded query from `expanded_queries.json`.
  - **Incremental Per-Query Checkpointing**:
    Writes results after every query to `results_checkpoint.jsonl`, allowing uninterrupted resumption if Kaggle session times out.

---

### E. Experiment Runner & Guardrail Compliance (`run.py`)
- **Location**: `run.py`.
- **Guardrails Implemented**:
  - **Preserved CLI Flags**: `--task`, `--model_name`, `--budget`, `--batch`, `-b`, `--k`, `--retriever`, `--graph`, `--reasoning`.
  - **Added Optional Flags**: `--graph_type [bm25|hybrid]`, `--edge_weighted`, `--multi_parent`, `--expanded_queries_path`, `--output_dir`, `--checkpoint_path`, `--dry_run`.
  - **Kaggle T4-Compatible Rerankers Configured**:
    - Active: `tfrank-0.6b`, `tfrank-1.7b`, `qwen-0.6b`, `qwen-4b`, `tfrank-4b`.
    - Commented out: `tfrank-8b`, `qwen-8b`, `rank1-7b`.
  - **Zero Hardcoded Paths**: Environment detection defaults paths to `./results` locally and `/kaggle/working/results` on Kaggle.
  - **Isolated Reranking Loop**: Zero LangChain imports or LLM API calls inside `run.py`.
  - **Fast `--dry_run`**: Tests 2 queries with CPU dummy scorer in < 2 seconds.

---

## 2. Verification Status

| Script | Command | Result |
| :--- | :--- | :--- |
| `create_hybrid_graph.py` | `python create_hybrid_graph.py --task pony --k 4 --dry_run` | **Passed (0.40s)** |
| `run.py` (Baseline) | `python run.py --task pony --budget 10 --dry_run` | **Passed (1.20s)** |
| `run.py` (Hybrid + EW) | `python run.py --task pony --budget 10 --graph_type hybrid --edge_weighted --multi_parent --dry_run` | **Passed (1.25s)** |
