import os
import json
import logging
from typing import Optional, Dict, Any
import numpy as np
from collections import Counter
import pandas as pd

try:
    import ir_datasets
    logger = ir_datasets.log.easy()
except Exception:
    logger = logging.getLogger("GAR")

try:
    import pyterrier as pt
    TransformerBase = pt.Transformer
except Exception:
    class TransformerBase:
        pass
    pt = None


class GAR(TransformerBase):
    """
    A transformer that implements the Graph-based Adaptive Re-ranker algorithm from
    MacAvaney et al. "Adaptive Re-Ranking with a Corpus Graph" CIKM 2022.

    Extended with:
      - Edge-Weighted Frontier Scoring: S_neighbor = S_parent * w(u, v)
      - Multi-Parent Aggregation: boosts frontier score when multiple scored parents point to same neighbor
      - Mid-Budget Query Swap: switches query to reasoning-expanded query at c/2
      - Per-Query Checkpointing: incremental saving to results_checkpoint.jsonl

    Required input columns: ['qid', 'query', 'docno', 'score', 'rank']
    Output columns: ['qid', 'query', 'docno', 'score', 'rank', 'iteration']
    where iteration defines the batch number which identified the document.
    """
    def __init__(self,
        scorer: Any,
        corpus_graph: Any,
        num_results: int = 1000,
        batch_size: Optional[int] = None,
        backfill: bool = True,
        enabled: bool = True,
        verbose: bool = False,
        edge_weighted: bool = False,
        multi_parent: bool = False,
        expanded_queries: Optional[Dict[str, str]] = None,
        checkpoint_path: Optional[str] = None):
        """
            GAR init method
            Args:
                scorer(pyterrier.Transformer): Transformer that scores query-document pairs.
                corpus_graph: A graph of the corpus (CorpusGraph or WeightedCorpusGraph).
                num_results(int): Maximum number of documents to score (budget c).
                batch_size(int): Number of documents to score at once (batch b).
                backfill(bool): If True, include initial un-scored docs at the end.
                enabled(bool): If False, standard reranking without graph traversal.
                verbose(bool): If True, print progress bar.
                edge_weighted(bool): If True, decay neighbor frontier scores by edge weight w(u,v).
                multi_parent(bool): If True, aggregate scores when multiple parents link to neighbor.
                expanded_queries(dict): Mapping of qid -> expanded reasoning query for mid-budget swap.
                checkpoint_path(str): Path to results_checkpoint.jsonl for per-query fault tolerance.
        """
        self.scorer = scorer
        self.corpus_graph = corpus_graph
        self.num_results = num_results
        if batch_size is None:
            batch_size = scorer.batch_size if hasattr(scorer, 'batch_size') else 16
        self.batch_size = batch_size
        self.backfill = backfill
        self.enabled = enabled
        self.verbose = verbose
        self.edge_weighted = edge_weighted
        self.multi_parent = multi_parent
        self.expanded_queries = expanded_queries or {}
        self.checkpoint_path = checkpoint_path

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies Graph-based Adaptive Re-ranking with optional edge-weighting,
        multi-parent aggregation, mid-budget query swap, and per-query checkpointing.
        """
        result = {'qid': [], 'query': [], 'docno': [], 'rank': [], 'score': [], 'iteration': []}

        # -------------------------------------------------------------------
        # 1. Load existing checkpoint to skip already-scored queries
        # -------------------------------------------------------------------
        completed_qids = set()
        if self.checkpoint_path and os.path.exists(self.checkpoint_path):
            try:
                with open(self.checkpoint_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            record = json.loads(line)
                            qid = str(record['qid'])
                            completed_qids.add(qid)
                            result['qid'].append(np.array([qid]))
                            result['query'].append(np.array([record['query']]))
                            result['docno'].append(record['docno'])
                            result['rank'].append(np.array([record['rank']]))
                            result['score'].append(record['score'])
                            result['iteration'].append(record['iteration'])
                if completed_qids:
                    print(f"Resuming from checkpoint: {len(completed_qids)} queries already scored.")
            except Exception as e:
                logger.warning(f"Error reading checkpoint: {e}")

        df_grouped = dict(iter(df.groupby(by='qid')))
        qids = list(df_grouped.keys())

        if self.verbose:
            qids = logger.pbar(qids, desc='adaptive re-ranking', unit='query')

        print("Starting GAR")
        for qid in qids:
            str_qid = str(qid)
            # Skip queries already recovered from checkpoint
            if str_qid in completed_qids:
                continue

            query_raw = df_grouped[qid]['query'].iloc[0]
            current_query = query_raw

            scores = {}
            res_map = [Counter(dict(zip(df_grouped[qid].docno, df_grouped[qid].score)))] # initial results
            if self.enabled:
                res_map.append(Counter()) # frontier
            frontier_data = {'minscore': float('inf')}
            iteration = 0

            mid_budget = self.num_results // 2

            while len(scores) < self.num_results and any(r for r in res_map):
                if len(res_map[iteration % len(res_map)]) == 0:
                    iteration += 1
                    continue
                this_res = res_map[iteration % len(res_map)]
                size = min(self.batch_size, self.num_results - len(scores))

                # Mid-budget query swap: switch to expanded query at step c/2
                if self.expanded_queries and len(scores) >= mid_budget:
                    swap_q = self.expanded_queries.get(str_qid, self.expanded_queries.get(qid, None))
                    if swap_q and current_query != swap_q:
                        current_query = swap_q
                        if self.verbose:
                            print(f"[GAR] Mid-budget query swap at step {len(scores)}/{self.num_results} for qid {str_qid}")

                batch = this_res.most_common(size)
                batch = pd.DataFrame(batch, columns=['docno', 'score'])
                batch['qid'] = qid
                batch['query'] = current_query

                batch_before = batch
                if not batch.empty:
                    batch = self.scorer(batch)

                if 'docno' not in batch.columns:
                    logger.error(f"Critical: 'docno' missing from scorer output! Output Columns: {batch.columns}")
                    logger.error(f"Input batch columns: {batch_before.columns}")
                    raise KeyError("docno column missing from scorer output")

                scores.update({k: (s, iteration) for k, s in zip(batch['docno'], batch['score'])})
                self._drop_docnos_from_counters(batch['docno'], res_map)

                if len(scores) < self.num_results and self.enabled:
                    self._update_frontier(batch, res_map[1], frontier_data, scores)
                iteration += 1

            # Prepare per-query result rows
            q_dids = []
            q_scores = []
            q_iters = []
            for did, (score, i) in Counter(scores).most_common():
                q_dids.append(did)
                q_scores.append(score)
                q_iters.append(i)

            # Backfill un-scored initial results
            if self.backfill and len(scores) < self.num_results:
                last_score = q_scores[-1] if q_scores else 0.0
                count = min(self.num_results - len(scores), len(res_map[0]))
                for i, (did, score) in enumerate(res_map[0].most_common()):
                    if i >= count:
                        break
                    q_dids.append(did)
                    q_scores.append(last_score - 1.0 - i)
                    q_iters.append(-1)

            n_items = len(q_dids)
            result['qid'].append(np.full(n_items, qid))
            result['query'].append(np.full(n_items, query_raw))
            result['rank'].append(np.arange(n_items))
            result['docno'].extend(q_dids)
            result['score'].extend(q_scores)
            result['iteration'].extend(q_iters)

            # Checkpoint this query incrementally
            if self.checkpoint_path:
                try:
                    os.makedirs(os.path.dirname(os.path.abspath(self.checkpoint_path)), exist_ok=True)
                    with open(self.checkpoint_path, 'a', encoding='utf-8') as f:
                        for r_idx in range(n_items):
                            record = {
                                'qid': str(qid),
                                'query': query_raw,
                                'docno': q_dids[r_idx],
                                'rank': int(r_idx),
                                'score': float(q_scores[r_idx]),
                                'iteration': int(q_iters[r_idx])
                            }
                            f.write(json.dumps(record) + '\n')
                except Exception as e:
                    logger.warning(f"Error writing checkpoint for qid {qid}: {e}")

        # Combine results across all queries
        if not result['docno']:
            return pd.DataFrame(columns=['qid', 'query', 'docno', 'rank', 'score', 'iteration'])

        return pd.DataFrame({
            'qid': np.concatenate(result['qid']),
            'query': np.concatenate(result['query']),
            'docno': result['docno'],
            'rank': np.concatenate(result['rank']),
            'score': result['score'],
            'iteration': result['iteration'],
        })

    def _update_frontier(self, scored_batch, frontier, frontier_data, scored_dids):
        """
        Updates the graph frontier with neighbors of newly scored documents.
        Supports:
          - Standard flat scores: S_neighbor = S_parent
          - Edge-Weighted Decay: S_neighbor = S_parent * w(u, v) (fixing paper's flat-score drop when k>16)
          - Multi-Parent Aggregation: Boost frontier score when multiple scored parents point to the same neighbor
        """
        remaining_budget = self.num_results - len(scored_dids)
        for score, did in sorted(zip(scored_batch.score, scored_batch.docno), reverse=True):
            if len(frontier) < remaining_budget or score >= frontier_data['minscore']:
                hit = False

                # Retrieve neighbors and optional edge weights
                try:
                    if self.edge_weighted and hasattr(self.corpus_graph, 'neighbours_weighted'):
                        target_neighbors, weights = self.corpus_graph.neighbours_weighted(did)
                    else:
                        target_neighbors = self.corpus_graph.neighbours(did)
                        weights = [1.0] * len(target_neighbors)
                except Exception as e:
                    logger.debug(f"Document {did} neighbor retrieval skipped: {e}")
                    continue

                for target_did, weight in zip(target_neighbors, weights):
                    if target_did not in scored_dids:
                        decayed_score = score * float(weight) if self.edge_weighted else score

                        if target_did not in frontier:
                            frontier[target_did] = decayed_score
                            hit = True
                        else:
                            if self.multi_parent:
                                # Multi-parent boost: combine parent signals
                                prev = frontier[target_did]
                                frontier[target_did] = max(prev, decayed_score) + 0.1 * min(prev, decayed_score)
                                hit = True
                            elif decayed_score > frontier[target_did]:
                                frontier[target_did] = decayed_score
                                hit = True

                if hit and score < frontier_data['minscore']:
                    frontier_data['minscore'] = score

    def _drop_docnos_from_counters(self, docnos, counters):
        for docno in docnos:
            for c in counters:
                c.pop(docno, None)
