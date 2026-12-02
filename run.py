import os
import sys
import pandas as pd
import numpy as np
import json
import argparse
import time

os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'

import multiprocessing
try:
    multiprocessing.set_start_method('spawn', force=True)
except RuntimeError:
    pass

from gar import GAR

try:
    import pyterrier as pt
    import pyterrier_alpha as pta
    import ir_datasets
    from ir_measures import nDCG, R
    from pyterrier_adaptive import CorpusGraph, NpTopKCorpusGraph
    from pyterrier_pisa import PisaIndex
    from get_model import GetRanker
except (ImportError, Exception):
    pt = None
    CorpusGraph = None
    NpTopKCorpusGraph = None
    PisaIndex = None
    GetRanker = None

# ---------------------------------------------------------------------------
# Supported Rerankers Compatible with Kaggle Free Tier (GPU T4 x2, 2x16 GB VRAM)
# ---------------------------------------------------------------------------
SUPPORTED_RERANKERS = {
    # --- ACTIVE: Run smoothly & fast on Kaggle T4 (16GB VRAM) in float16 ---
    "tfrank-0.6b": "tfrank-0.6b",          # Fast (~6-8 mins per subset)
    "tfrank-1.7b": "tfrank-1.7b",          # Best speed-to-accuracy sweet spot on T4 (~15 mins)
    "qwen-0.6b": "Qwen/Qwen3-Reranker-0.6B",
    "qwen-4b": "Qwen/Qwen3-Reranker-4B",  # Fits T4 in fp16 with batch_size=8
    "tfrank-4b": "tfrank-4b",              # Fits T4 in fp16 with batch_size=8
    # --- COMMENTED OUT: Tight on 16GB T4 or too slow (uncomment on A100/L4/H100) ---
    # "tfrank-8b": "tfrank-8b",            # ~16GB weights alone (risks CUDA OOM on T4)
    # "qwen-8b": "Qwen/Qwen3-Reranker-8B",# ~16GB weights alone (risks CUDA OOM on T4)
    # "rank1-7b": "jhu-clsp/rank1-7b",     # Generates long CoT tokens (takes 2+ hrs per subset on T4)
}


def main():
    parser = argparse.ArgumentParser(description="Reproduce and evaluate GAR on BRIGHT benchmark")
    # --- Original CLI flags (preserved 100% for full reproducibility) ---
    parser.add_argument('--task', type=str, default="biology")
    parser.add_argument('--model_name', type=str, default="tfrank-0.6b")
    parser.add_argument('--budget', type=int, default=50)
    parser.add_argument("--batch", "-b", dest="batch", type=int, default=16,
                        help="Batch size for reranker (b in paper)")
    parser.add_argument("--graph", type=str, default="gbm25")
    parser.add_argument("--retriever", type=str, default="bm25")
    parser.add_argument("--k", type=int, default=16, help="k for graph based ranking")
    parser.add_argument("--reasoning", action='store_true', help="Use reasoning mode (/think)")

    # --- New optional flags behind explicit guards ---
    parser.add_argument("--graph_type", type=str, default="bm25",
                        choices=["bm25", "hybrid"],
                        help="Corpus graph type: 'bm25' (original) or 'hybrid' (BM25+FAISS)")
    parser.add_argument("--edge_weighted", action='store_true',
                        help="Enable edge-weighted frontier decay: S_neighbor = S_parent * w(u,v)")
    parser.add_argument("--multi_parent", action='store_true',
                        help="Enable multi-parent score aggregation for frontier neighbors")
    parser.add_argument("--no_gar", action='store_true',
                        help="Disable GAR graph traversal (standard retrieve-then-rerank pipeline)")
    parser.add_argument("--bm25_only", action='store_true',
                        help="Run first-stage BM25 retrieval only (no GPU reranker, no GAR)")
    parser.add_argument("--rag_mode", type=str, default="mid_budget",
                        choices=["mid_budget", "full"],
                        help="RAG query expansion mode: 'mid_budget' (swap at c/2) or 'full' (use expanded queries from step 0)")
    parser.add_argument("--expanded_queries_path", type=str, default=None,
                        help="Path to expanded_queries.json for query expansion")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Directory to save final ranked results (defaults to ./results locally, /kaggle/working/results on Kaggle)")
    parser.add_argument("--checkpoint_path", type=str, default=None,
                        help="Path to results_checkpoint.jsonl for per-query fault-tolerant resume")
    parser.add_argument("--graph_dir", type=str, default=None,
                        help="Custom path to graph folder (e.g., /kaggle/input/gar-artifacts/...)")
    parser.add_argument("--index_dir", type=str, default=None,
                        help="Custom path to PISA index folder")
    parser.add_argument("--dry_run", action='store_true',
                        help="Dry run: test execution on 2 queries with CPU dummy scorer in <5s")

    args = parser.parse_args()

    # --- Environment detection and zero-hardcoded paths ---
    is_kaggle = os.path.exists("/kaggle/working")
    if args.output_dir is None:
        args.output_dir = "/kaggle/working/results" if is_kaggle else "./results"
    os.makedirs(args.output_dir, exist_ok=True)

    def resolve_kaggle_path(candidates, fallback):
        for cand in candidates:
            if os.path.exists(cand):
                return cand
        return fallback

    # --- Load expanded queries (if provided) ---
    expanded_queries = {}
    if args.expanded_queries_path:
        eq_path = args.expanded_queries_path
        if not os.path.exists(eq_path) and is_kaggle:
            eq_path = os.path.join("/kaggle/input/gar-artifacts", os.path.basename(eq_path))
        if os.path.exists(eq_path):
            with open(eq_path, 'r', encoding='utf-8') as f:
                expanded_queries = json.load(f)
            print(f"Loaded {len(expanded_queries)} expanded queries from {eq_path}")
        elif args.dry_run:
            print(f"[DRY RUN] expanded_queries_path '{eq_path}' not found, generating mock expanded queries.")
            expanded_queries = {
                f'{args.task}_q1': f'{args.task} reasoning concept expansion for query 1',
                f'{args.task}_q2': f'{args.task} reasoning concept expansion for query 2'
            }
        else:
            raise FileNotFoundError(
                f"expanded_queries_path '{eq_path}' not found. "
                "Generate it first with build_rag_queries.py or fix --expanded_queries_path."
            )

    # --- Compute deterministic permutation tag & collision-free checkpoint path ---
    model_tag = "bm25" if args.bm25_only else args.model_name
    tag_parts = []
    if args.bm25_only:
        pass
    elif args.no_gar:
        tag_parts.append("nogar")
    else:
        tag_parts.append(args.graph_type)
        if args.edge_weighted:
            tag_parts.append("ew")
        if args.multi_parent:
            tag_parts.append("mp")
    if expanded_queries:
        tag_parts.append("fullrag" if (args.rag_mode == "full" or args.bm25_only) else "rag")
    tag = "_".join(tag_parts) if tag_parts else "base"

    if args.checkpoint_path is None:
        args.checkpoint_path = os.path.join(args.output_dir, f"{args.task}_{model_tag}_{tag}_checkpoint.jsonl")

    # --- Resolve and load graph (only needed when GAR is enabled) ---
    graph = None
    if not args.bm25_only and not args.no_gar:
        if args.graph_dir is not None:
            graph_path = args.graph_dir
        elif args.graph_type == "hybrid":
            graph_path = resolve_kaggle_path(
                [
                    f"/kaggle/input/gar-artifacts/{args.task}.ghybrid.{args.k}",
                    f"/kaggle/input/gar-artifacts/graphs/hybrid/{args.task}.ghybrid.{args.k}",
                    f"./graphs/hybrid/{args.task}.ghybrid.{args.k}",
                ],
                f"./graphs/hybrid/{args.task}.ghybrid.{args.k}",
            )
        else:
            graph_path = resolve_kaggle_path(
                [
                    f"/kaggle/input/gar-artifacts/{args.task}.gbm25.{args.k}",
                    f"/kaggle/input/gar-artifacts/graphs/pisa/{args.task}.gbm25.{args.k}",
                    f"./graphs/pisa/{args.task}.gbm25.{args.k}",
                ],
                f"./graphs/pisa/{args.task}.gbm25.{args.k}",
            )

        if args.dry_run:
            if args.graph_type == "hybrid" and os.path.exists(graph_path):
                from hybrid_corpus_graph import WeightedCorpusGraph
                graph = WeightedCorpusGraph.load(graph_path)
                print(f"Loaded hybrid weighted graph: {graph}")
            elif args.graph_type == "bm25" and (NpTopKCorpusGraph is not None or CorpusGraph is not None) and os.path.exists(graph_path):
                graph = NpTopKCorpusGraph(graph_path, k=args.k) if NpTopKCorpusGraph is not None else CorpusGraph.load(graph_path)
                print(f"Loaded BM25 corpus graph: {graph}")
            else:
                print(f"[DRY RUN] Using lightweight mock graph for rapid CPU testing")
                mock_docs = [f"{args.task}_doc_{i}" for i in range(30)]
                class MockGraph:
                    def __init__(self, docs):
                        self.docnos = docs
                    def neighbours(self, did):
                        return [d for d in self.docnos if d != did][:args.k]
                    def neighbours_weighted(self, did):
                        n = self.neighbours(did)
                        weights = np.array([max(0.1, 1.0 - 0.05 * i) for i in range(len(n))], dtype=np.float32)
                        return n, weights
                    def __repr__(self):
                        return f"MockGraph(docs={len(self.docnos)}, k={args.k})"
                graph = MockGraph(mock_docs)
        elif args.graph_type == "hybrid":
            from hybrid_corpus_graph import WeightedCorpusGraph
            graph = WeightedCorpusGraph.load(graph_path)
            print(f"Loaded hybrid weighted graph: {graph}")
        else:
            graph = NpTopKCorpusGraph(graph_path, k=args.k) if NpTopKCorpusGraph is not None else CorpusGraph.load(graph_path)
            print(f"Loaded BM25 corpus graph: {graph}")

    # -----------------------------------------------------------------------
    # MANDATORY --dry_run validation (<5 seconds, 2 queries, dummy CPU scorer)
    # -----------------------------------------------------------------------
    if args.dry_run:
        print("=" * 60)
        print("  [DRY RUN] Testing 2 queries on CPU with dummy scorer")
        print("=" * 60)

        # 2 mock queries
        topics = pd.DataFrame([
            {'qid': f'{args.task}_q1', 'query': f'Sample reasoning query 1 for {args.task}'},
            {'qid': f'{args.task}_q2', 'query': f'Sample reasoning query 2 for {args.task}'}
        ])

        if (args.rag_mode == "full" or args.bm25_only) and expanded_queries:
            topics['query'] = topics.apply(
                lambda row: expanded_queries.get(str(row['qid']), row['query']), axis=1
            )
            print("   [RAG Full] Swapped initial query with expanded reasoning query")

        # Base transformer class fallback
        BaseTrans = pt.Transformer if pt is not None else object

        # Dummy retriever returning 10 docs per query
        class DummyRetriever(BaseTrans):
            def transform(self, df):
                rows = []
                for qid in df['qid'].unique():
                    q_text = df[df['qid'] == qid]['query'].iloc[0]
                    for r in range(10):
                        docno = graph.docnos[r] if hasattr(graph, 'docnos') and r < len(graph.docnos) else f"doc_{r}"
                        rows.append({'qid': qid, 'query': q_text, 'docno': docno, 'score': 10.0 - r, 'rank': r})
                return pd.DataFrame(rows)

        # Dummy scorer assigning fast random scores on CPU
        class DummyScorer(BaseTrans):
            def __call__(self, df):
                return self.transform(df)

            def transform(self, df):
                df = df.copy()
                df['score'] = np.random.rand(len(df)).astype(float)
                return df

        retriever = DummyRetriever()
        scorer = DummyScorer()

        print("1. Testing initial retrieval...")
        initial_results = retriever.transform(topics)
        print(f"   Retrieved {len(initial_results)} initial documents")

        if args.bm25_only:
            print("2. Running BM25-only mode (skipping reranker and GAR)...")
            final_results = initial_results
        elif args.no_gar:
            print("2. Testing standard reranker (no GAR)...")
            final_results = scorer.transform(initial_results)
            print(f"   Scored {len(final_results)} documents")
        else:
            print("2. Testing baseline scorer...")
            scored_results = scorer.transform(initial_results)
            print(f"   Scored {len(scored_results)} documents")

            print("3. Testing GAR with new parameters...")
            dryrun_checkpoint = os.path.join(args.output_dir, f"{args.task}_{model_tag}_{tag}_dryrun_checkpoint.jsonl")
            if os.path.exists(dryrun_checkpoint):
                os.remove(dryrun_checkpoint)

            gar_module = GAR(
                scorer=scorer,
                corpus_graph=graph,
                num_results=args.budget,
                batch_size=args.batch,
                edge_weighted=args.edge_weighted,
                multi_parent=args.multi_parent,
                expanded_queries=expanded_queries,
                checkpoint_path=dryrun_checkpoint,
                verbose=False
            )
            final_results = gar_module.transform(initial_results)
            print(f"   GAR returned {len(final_results)} documents across 2 queries")

        # Save dummy run output
        dummy_out = os.path.join(args.output_dir, f"{args.task}_{model_tag}_{tag}.res")
        if pt is not None:
            pt.io.write_results(final_results, dummy_out)
        else:
            with open(dummy_out, "w") as f:
                for idx, row in final_results.iterrows():
                    f.write(f"{row['qid']} Q0 {row['docno']} {row['rank']} {row['score']:.6f} dry_run\n")
        print(f"4. Verified TREC output write: {dummy_out}")
        print("\n[DRY RUN] All components passed successfully in <5s.")
        return

    # -----------------------------------------------------------------------
    # FULL GPU / BENCHMARK PIPELINE
    # -----------------------------------------------------------------------
    if pt is None:
        raise ImportError(
            "PyTerrier is required for the full benchmark pipeline. "
            "Please ensure you run in an environment with PyTerrier installed "
            "(e.g., WSL, Linux, or Kaggle GPU notebook). For fast verification, use --dry_run."
        )
    dataset = pt.get_dataset(f'irds:bright/{args.task}')

    class TextLoader(pt.Transformer):
        """Swaps 'query' (gpt4_reason) with 'text' column for re-ranking"""
        def __init__(self, docstore):
            self.docstore = docstore
            file_name = f"./indexes/pisa/stackoverflow/docnos_with_space.json"
            self.docnos_with_space = {}
            if os.path.exists(file_name):
                with open(file_name, 'r') as f:
                    self.docnos_with_space = json.load(f)
            super().__init__()

        def transform(self, df):
            df = df.copy()
            def get_text(docno):
                if docno in self.docnos_with_space:
                    return self.docstore.get(self.docnos_with_space[docno]).text
                return self.docstore.get(docno).text
            df['text'] = df['docno'].apply(get_text)
            return df

    if args.index_dir is not None:
        index_path = args.index_dir
    else:
        index_path = resolve_kaggle_path(
            [
                f"/kaggle/input/gar-artifacts/indexes/pisa/{args.task}",
                f"/kaggle/input/gar-artifacts/{args.task}",
                f"./indexes/pisa/{args.task}",
            ],
            f"./indexes/pisa/{args.task}",
        )
    index = PisaIndex(index_path)
    bm25_base = index.bm25(num_results=100, k1=0.9, b=0.4)
    retriever = pt.rewrite.tokenise() >> bm25_base >> pt.rewrite.reset()

    topics = dataset.get_topics()
    qrels = dataset.get_qrels()
    topics = topics[['qid', 'text']].rename(columns={'text': 'query'})

    if (args.rag_mode == "full" or args.bm25_only) and expanded_queries:
        topics['query'] = topics.apply(
            lambda row: expanded_queries.get(str(row['qid']), row['query']), axis=1
        )
        print("Using expanded reasoning queries for initial retrieval and reranking.")

    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)

    if args.bm25_only:
        print(f"Running BM25-only retrieval (budget={args.budget}, tag={tag})...")
        active_pipeline = retriever % args.budget
        pipeline_name = f'{args.retriever}.c{args.budget}_{tag}'
    else:
        ranker = GetRanker(
            model_name=args.model_name,
            batch_size=args.batch,
            task=args.task,
            reasoning=args.reasoning
        )
        if isinstance(ranker, tuple):
            ranker = ranker[0]
        print(f"Using {args.model_name} ranker (batch_size={args.batch})")

        if args.task == "stackoverflow":
            ir_dataset = ir_datasets.load(f'bright/{args.task}')
            text_loader = TextLoader(ir_dataset.docs_store())
            scorer = text_loader >> ranker
        else:
            scorer = pt.text.get_text(dataset, 'text') >> ranker

        if args.no_gar:
            print(f"Running standard reranker without GAR (budget={args.budget}, tag={tag})...")
            active_pipeline = retriever % args.budget >> scorer
            pipeline_name = f'{args.retriever}_{args.model_name}.c{args.budget}_{tag}'
        else:
            gar_transformer = GAR(
                scorer=scorer,
                corpus_graph=graph,
                batch_size=args.batch,
                num_results=args.budget,
                edge_weighted=args.edge_weighted,
                multi_parent=args.multi_parent,
                expanded_queries=expanded_queries,
                checkpoint_path=args.checkpoint_path,
                verbose=True
            )
            active_pipeline = retriever % args.budget >> gar_transformer
            pipeline_name = f'{args.retriever}_GAR({args.model_name}).c{args.budget}_{tag}'

    # Execute only the requested permutation once, save run file, and evaluate
    final_res_df = active_pipeline.transform(topics)
    output_file = os.path.join(args.output_dir, f'{args.task}_{model_tag}_{tag}.res')
    pt.io.write_results(final_res_df, output_file)
    print(f"Saved final run file to: {output_file}")

    metrics_dict = pt.Evaluate(
        final_res_df,
        qrels,
        metrics=[nDCG@10, nDCG@args.budget, R@10, R@args.budget]
    )
    print(f"\nTask: {args.task} | Pipeline: {pipeline_name}")
    print(pd.DataFrame([metrics_dict], index=[pipeline_name]).T)


if __name__ == '__main__':
    main()
