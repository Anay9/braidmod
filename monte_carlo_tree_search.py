#!/usr/bin/env python3
import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from reservoir_search_braidmod import (
    MATRIX_DTYPE,
    PERMUTATIONS_S4,
    SCORE_DTYPE,
    BaseScoreFunction,
    HybridScoreFunction,
    ModelConfusionScoreFunction,
    ProjlenScoreFunction,
    GarsideTables,
    _build_garside_tables,
    _build_initial_frontier,
    _monomial_target_match_batch,
    _right_multiply_simple_batch,
    compute_projlen_batch,
    resolve_device,
    set_seed,
)


@dataclass
class MCTSConfig:
    p: int
    max_depth: int
    iterations: int
    search_D: int
    checkpoint: Optional[str]
    score_type: str
    device: str
    seed: int
    ucb_c: float
    rollout_depth: int
    rollout_value: str
    score_chunk_size: int
    topk_save: int
    save_kernel_hits: int
    progress_interval: int
    out_json: Optional[str]
    projlen_weight: float = 1.0
    confusion_weight: float = 1.0


@dataclass
class MCTSNode:
    node_id: int
    parent_id: Optional[int]
    action_factor_id: Optional[int]
    depth: int
    tensor: torch.Tensor
    min_degree: torch.Tensor
    last_factor_id: int
    factor_ids: Tuple[int, ...]
    children: Dict[int, int]
    untried_actions: Optional[List[int]]
    visits: int = 0
    value_sum: float = 0.0
    best_value: float = float("-inf")
    immediate_value: Optional[float] = None

    @property
    def mean_value(self) -> float:
        if self.visits == 0:
            return 0.0
        return self.value_sum / float(self.visits)


@dataclass
class EvaluatedState:
    value: float
    factor_ids: Tuple[int, ...]
    tensor: torch.Tensor
    min_degree: torch.Tensor
    last_factor_id: int
    depth: int
    projlen: int
    source: str


def ucb_score(parent_visits: int, child: MCTSNode, exploration_constant: float) -> float:
    """
    Upper-confidence score used during tree selection.

    Values are maximized: exploitation is the child's mean backed-up confusion
    score, while exploration favors children that have received fewer visits.
    """
    if child.visits == 0:
        return float("inf")
    exploration = exploration_constant * math.sqrt(
        math.log(float(max(parent_visits, 1)) + 1.0) / float(child.visits)
    )
    return child.mean_value + exploration


def factor_ids_to_gnf(factor_ids: Sequence[int]) -> List[List[int]]:
    return [list(PERMUTATIONS_S4[int(factor_id)]) for factor_id in factor_ids]


class MCTSValueFunction:
    """
    Batched value function for MCTS states.

    `confusion` maximizes normalized entropy. `target_xent` maximizes normalized
    cross-entropy against the true last Garside factor. `projlen` is included for
    model-free smoke tests and ablations, and `hybrid` combines projective length
    with entropy confusion using the same weights as the reservoir search.
    """

    def __init__(self, config: MCTSConfig, device: torch.device):
        self.config = config
        self.device = device
        self.scorer = self._build_scorer(config, device)
        self.projlen = ProjlenScoreFunction(device=device, search_D=config.search_D, bucket_mode="score")
        self.identity_coeff = torch.eye(3, dtype=MATRIX_DTYPE, device=device)

    def _build_scorer(self, config: MCTSConfig, device: torch.device) -> BaseScoreFunction:
        if config.score_type == "projlen":
            return ProjlenScoreFunction(device=device, search_D=config.search_D, bucket_mode="score")
        if config.score_type == "confusion":
            if not config.checkpoint:
                raise ValueError("--checkpoint is required for --score-type=confusion")
            return ModelConfusionScoreFunction(
                checkpoint_path=config.checkpoint,
                device=device,
                score_chunk_size=config.score_chunk_size,
                expected_p=config.p,
                metric_type="entropy",
            )
        if config.score_type == "target_xent":
            if not config.checkpoint:
                raise ValueError("--checkpoint is required for --score-type=target_xent")
            return ModelConfusionScoreFunction(
                checkpoint_path=config.checkpoint,
                device=device,
                score_chunk_size=config.score_chunk_size,
                expected_p=config.p,
                metric_type="target_xent",
            )
        if config.score_type == "hybrid":
            if not config.checkpoint:
                raise ValueError("--checkpoint is required for --score-type=hybrid")
            return HybridScoreFunction(
                device=device,
                p=config.p,
                search_D=config.search_D,
                checkpoint_path=config.checkpoint,
                score_chunk_size=config.score_chunk_size,
                projlen_weight=config.projlen_weight,
                confusion_weight=config.confusion_weight,
                confusion_metric_type="entropy",
            )
        raise ValueError(f"Unsupported score type: {config.score_type}")

    def score_states(
        self,
        tensors: Sequence[torch.Tensor],
        min_degrees: Sequence[torch.Tensor],
        lengths: Sequence[int],
        last_factor_ids: Sequence[int],
    ) -> torch.Tensor:
        if not tensors:
            return torch.empty(0, dtype=SCORE_DTYPE, device=self.device)

        batch_tensors = torch.stack([tensor.to(device=self.device, dtype=MATRIX_DTYPE) for tensor in tensors], dim=0)
        batch_min_degrees = torch.stack(
            [min_degree.to(device=self.device, dtype=torch.int32).reshape(()) for min_degree in min_degrees],
            dim=0,
        )
        batch_lengths = torch.tensor(lengths, dtype=torch.int32, device=self.device)
        target_ids = torch.tensor(last_factor_ids, dtype=torch.int16, device=self.device)
        scores = self.scorer.score_batch(
            batch_tensors,
            min_degrees=batch_min_degrees,
            lengths=batch_lengths,
            target_factor_ids=target_ids,
        )
        return scores.raw_scores.to(SCORE_DTYPE)

    def projlens(self, tensors: Sequence[torch.Tensor]) -> torch.Tensor:
        if not tensors:
            return torch.empty(0, dtype=torch.int32, device=self.device)
        batch_tensors = torch.stack([tensor.to(device=self.device, dtype=MATRIX_DTYPE) for tensor in tensors], dim=0)
        return compute_projlen_batch(batch_tensors)


class GarsideMCTS:
    def __init__(self, config: MCTSConfig):
        self.config = config
        self.device = resolve_device(config.device)
        set_seed(config.seed)
        random.seed(config.seed)

        self.tables = _build_garside_tables(config.p, self.device)
        self.value_function = MCTSValueFunction(config, self.device)
        self.nodes: List[MCTSNode] = []
        self.root_id = self._create_root()
        self.best_states: List[dict] = []
        self.best_state_by_path: Dict[Tuple[int, ...], dict] = {}
        self.kernel_hits: List[dict] = []
        self.kernel_hit_paths: set[Tuple[str, Tuple[int, ...]]] = set()
        self.start_time = 0.0

    @property
    def root(self) -> MCTSNode:
        return self.nodes[self.root_id]

    def _create_root(self) -> int:
        frontier = _build_initial_frontier(
            config=type(
                "InitialFrontierConfig",
                (),
                {"search_D": self.config.search_D, "max_length": max(1, self.config.max_depth)},
            )(),
            device=self.device,
        )
        root = MCTSNode(
            node_id=0,
            parent_id=None,
            action_factor_id=None,
            depth=0,
            tensor=frontier.tensors[0],
            min_degree=frontier.min_degrees[0],
            last_factor_id=-1,
            factor_ids=(),
            children={},
            untried_actions=None,
        )
        self.nodes.append(root)
        return root.node_id

    def valid_suffix_ids(self, node: MCTSNode) -> List[int]:
        return valid_suffix_ids(node.last_factor_id, node.depth, self.tables)

    def _ensure_untried_actions(self, node: MCTSNode) -> None:
        if node.untried_actions is not None:
            return
        node.untried_actions = self.valid_suffix_ids(node)
        random.shuffle(node.untried_actions)

    def _select(self) -> MCTSNode:
        node = self.root
        while node.depth < self.config.max_depth:
            self._ensure_untried_actions(node)
            if node.untried_actions:
                return node
            if not node.children:
                return node
            node = max(
                (self.nodes[child_id] for child_id in node.children.values()),
                key=lambda child: ucb_score(node.visits, child, self.config.ucb_c),
            )
        return node

    def _expand_one(self, node: MCTSNode) -> MCTSNode:
        self._ensure_untried_actions(node)
        if node.depth >= self.config.max_depth or not node.untried_actions:
            return node

        factor_id = int(node.untried_actions.pop())
        child_tensor, child_min_degree = right_multiply_state(
            tensor=node.tensor,
            min_degree=node.min_degree,
            suffix_id=factor_id,
            tables=self.tables,
            p=self.config.p,
        )
        child = MCTSNode(
            node_id=len(self.nodes),
            parent_id=node.node_id,
            action_factor_id=factor_id,
            depth=node.depth + 1,
            tensor=child_tensor,
            min_degree=child_min_degree,
            last_factor_id=factor_id,
            factor_ids=node.factor_ids + (factor_id,),
            children={},
            untried_actions=None,
        )
        self.nodes.append(child)
        node.children[factor_id] = child.node_id
        return child

    def _random_rollout_states(self, start: MCTSNode) -> List[EvaluatedState]:
        tensors = [start.tensor]
        min_degrees = [start.min_degree]
        lengths = [start.depth]
        last_factor_ids = [start.last_factor_id]
        factor_paths = [start.factor_ids]
        sources = ["tree"]

        tensor = start.tensor
        min_degree = start.min_degree
        depth = start.depth
        last_factor_id = start.last_factor_id
        factor_ids = start.factor_ids

        rollout_limit = min(self.config.max_depth, start.depth + self.config.rollout_depth)
        while depth < rollout_limit:
            actions = valid_suffix_ids(last_factor_id, depth, self.tables)
            if not actions:
                break
            factor_id = random.choice(actions)
            tensor, min_degree = right_multiply_state(
                tensor=tensor,
                min_degree=min_degree,
                suffix_id=factor_id,
                tables=self.tables,
                p=self.config.p,
            )
            depth += 1
            last_factor_id = factor_id
            factor_ids = factor_ids + (factor_id,)
            tensors.append(tensor)
            min_degrees.append(min_degree)
            lengths.append(depth)
            last_factor_ids.append(last_factor_id)
            factor_paths.append(factor_ids)
            sources.append("rollout")

        scores = self.value_function.score_states(tensors, min_degrees, lengths, last_factor_ids)
        projlens = self.value_function.projlens(tensors)
        states = []
        for idx, score in enumerate(scores.tolist()):
            states.append(
                EvaluatedState(
                    value=float(score),
                    factor_ids=factor_paths[idx],
                    tensor=tensors[idx],
                    min_degree=min_degrees[idx],
                    last_factor_id=int(last_factor_ids[idx]),
                    depth=int(lengths[idx]),
                    projlen=int(projlens[idx].item()),
                    source=sources[idx],
                )
            )
        return states

    def _simulate(self, node: MCTSNode) -> Tuple[float, List[EvaluatedState]]:
        states = self._random_rollout_states(node)
        if not states:
            return 0.0, []
        node.immediate_value = states[0].value
        if self.config.rollout_value == "final":
            return states[-1].value, states
        if self.config.rollout_value == "max":
            return max(state.value for state in states), states
        if self.config.rollout_value == "mean":
            return sum(state.value for state in states) / float(len(states)), states
        raise ValueError(f"Unsupported rollout_value: {self.config.rollout_value}")

    def _backpropagate(self, node: MCTSNode, value: float) -> None:
        current: Optional[MCTSNode] = node
        while current is not None:
            current.visits += 1
            current.value_sum += float(value)
            current.best_value = max(current.best_value, float(value))
            current = self.nodes[current.parent_id] if current.parent_id is not None else None

    def _record_evaluated_states(self, states: Sequence[EvaluatedState]) -> None:
        for state in states:
            record = serialize_state(state, score_type=self.config.score_type)
            existing = self.best_state_by_path.get(state.factor_ids)
            if existing is None or record["score"] > existing["score"]:
                self.best_state_by_path[state.factor_ids] = record
            self._record_kernel_hit(state, record)

        self.best_states = sorted(self.best_state_by_path.values(), key=lambda item: item["score"], reverse=True)
        if len(self.best_states) > max(self.config.topk_save * 4, self.config.topk_save):
            self.best_states = self.best_states[: self.config.topk_save]
            self.best_state_by_path = {tuple(record["factor_ids"]): record for record in self.best_states}

    def _record_kernel_hit(self, state: EvaluatedState, record: dict) -> None:
        if len(self.kernel_hits) >= self.config.save_kernel_hits:
            return
        tensor_batch = state.tensor.unsqueeze(0)
        min_degree_batch = state.min_degree.reshape(1)
        identity_match = _monomial_target_match_batch(
            tensor_batch,
            min_degree_batch,
            target_coeff=self.value_function.identity_coeff,
            target_degree=0,
            p=self.config.p,
        )
        delta_match = _monomial_target_match_batch(
            tensor_batch,
            min_degree_batch,
            target_coeff=self.tables.delta_coeff,
            target_degree=self.tables.delta_degree,
            p=self.config.p,
        )
        identity_mask, identity_support, identity_coeffs, identity_scalar_degrees = identity_match
        delta_mask, delta_support, delta_coeffs, delta_scalar_degrees = delta_match
        if bool(identity_mask[0].item()):
            path_key = ("identity", state.factor_ids)
            if path_key in self.kernel_hit_paths:
                return
            self.kernel_hit_paths.add(path_key)
            hit = dict(record)
            hit.update(
                {
                    "kernel_type": "identity",
                    "delta_power": 0,
                    "support_degree": int(identity_support[0].item()),
                    "scalar_degree": int(identity_scalar_degrees[0].item()),
                    "scalar_coeff_mod_p": int(identity_coeffs[0].item()),
                }
            )
            self.kernel_hits.append(hit)
        elif bool(delta_mask[0].item()):
            path_key = ("delta", state.factor_ids)
            if path_key in self.kernel_hit_paths:
                return
            self.kernel_hit_paths.add(path_key)
            hit = dict(record)
            hit.update(
                {
                    "kernel_type": "delta",
                    "delta_power": 1,
                    "support_degree": int(delta_support[0].item()),
                    "scalar_degree": int(delta_scalar_degrees[0].item()),
                    "scalar_coeff_mod_p": int(delta_coeffs[0].item()),
                }
            )
            self.kernel_hits.append(hit)

    def _progress_summary(self, iteration: int, last_value: float) -> dict:
        elapsed = time.time() - self.start_time
        expanded = len(self.nodes) - 1
        best_score = self.best_states[0]["score"] if self.best_states else None
        root_visits = self.root.visits
        best_root_children = sorted(
            (self.nodes[child_id] for child_id in self.root.children.values()),
            key=lambda child: child.mean_value,
            reverse=True,
        )[:5]
        return {
            "iteration": iteration,
            "expanded_nodes": expanded,
            "root_visits": root_visits,
            "last_value": last_value,
            "best_score": best_score,
            "elapsed_sec": round(elapsed, 4),
            "top_root_children": [
                {
                    "factor_id": int(child.action_factor_id),
                    "factor": list(PERMUTATIONS_S4[int(child.action_factor_id)]),
                    "visits": child.visits,
                    "mean_value": child.mean_value,
                    "best_value": child.best_value,
                    "immediate_value": child.immediate_value,
                }
                for child in best_root_children
            ],
        }

    def run(self) -> dict:
        self.start_time = time.time()
        progress: List[dict] = []

        for iteration in range(1, self.config.iterations + 1):
            selected = self._select()
            expanded = self._expand_one(selected)
            value, states = self._simulate(expanded)
            self._backpropagate(expanded, value)
            self._record_evaluated_states(states)

            if self.config.progress_interval > 0 and (
                iteration == 1 or iteration % self.config.progress_interval == 0
            ):
                summary = self._progress_summary(iteration, value)
                progress.append(summary)
                print(
                    f"iter={iteration} nodes={summary['expanded_nodes']} "
                    f"value={value:.6f} best={summary['best_score']:.6f} "
                    f"elapsed={summary['elapsed_sec']:.2f}s"
                )

        self.best_states.sort(key=lambda item: item["score"], reverse=True)
        best_states = self.best_states[: self.config.topk_save]
        root_children = sorted(
            (self.nodes[child_id] for child_id in self.root.children.values()),
            key=lambda child: child.mean_value,
            reverse=True,
        )
        result = {
            "config": asdict(self.config),
            "device_resolved": str(self.device),
            "iterations_completed": self.config.iterations,
            "expanded_nodes": len(self.nodes) - 1,
            "root_visits": self.root.visits,
            "best_candidates": best_states,
            "kernel_hits": self.kernel_hits,
            "root_child_stats": [serialize_node(child) for child in root_children],
            "progress": progress,
            "total_time_sec": round(time.time() - self.start_time, 4),
        }
        return result


def valid_suffix_ids(last_factor_id: int, depth: int, tables: GarsideTables) -> List[int]:
    if depth == 0:
        return [int(x) for x in tables.first_factor_ids.detach().cpu().tolist()]

    parent_id = int(last_factor_id)
    if parent_id < 0:
        return []
    count = int(tables.num_valid_suffixes[parent_id].item())
    suffixes = tables.valid_suffixes[parent_id, :count]
    return [int(x) for x in suffixes.detach().cpu().tolist()]


def right_multiply_state(
    tensor: torch.Tensor,
    min_degree: torch.Tensor,
    suffix_id: int,
    tables: GarsideTables,
    p: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    suffix_ids = torch.tensor([int(suffix_id)], dtype=torch.long, device=tensor.device)
    child_tensors, child_min_degrees = _right_multiply_simple_batch(
        parent_tensors=tensor.unsqueeze(0),
        parent_min_degrees=min_degree.reshape(1),
        suffix_ids=suffix_ids,
        simple_shift_mats=tables.simple_shift_mats,
        p=int(p),
    )
    return child_tensors[0], child_min_degrees[0]


def serialize_state(state: EvaluatedState, score_type: str) -> dict:
    return {
        "score": float(state.value),
        "score_type": score_type,
        "source": state.source,
        "garside_length": int(state.depth),
        "burau_min_degree": int(state.min_degree.item()),
        "projlen": int(state.projlen),
        "factor_ids": [int(x) for x in state.factor_ids],
        "gnf_factors": factor_ids_to_gnf(state.factor_ids),
    }


def serialize_node(node: MCTSNode) -> dict:
    return {
        "node_id": node.node_id,
        "parent_id": node.parent_id,
        "action_factor_id": node.action_factor_id,
        "action_factor": None if node.action_factor_id is None else list(PERMUTATIONS_S4[node.action_factor_id]),
        "garside_length": node.depth,
        "visits": node.visits,
        "mean_value": node.mean_value,
        "best_value": node.best_value,
        "immediate_value": node.immediate_value,
        "factor_ids": [int(x) for x in node.factor_ids],
        "gnf_factors": factor_ids_to_gnf(node.factor_ids),
        "num_children": len(node.children),
        "num_untried_actions": None if node.untried_actions is None else len(node.untried_actions),
    }


def run_mcts_search(config: MCTSConfig) -> dict:
    return GarsideMCTS(config).run()


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Monte Carlo tree search over positive B4 Garside normal-form prefixes. "
            "Nodes are braid prefixes; UCB guides tree traversal; model confusion is backed up as value."
        )
    )
    parser.add_argument("--p", type=int, default=5, help="Modulus p for Burau arithmetic")
    parser.add_argument("--max-depth", type=int, required=True, help="Depth cutoff in Garside factors")
    parser.add_argument("--iterations", type=int, required=True, help="Number of MCTS iterations")
    parser.add_argument(
        "--search-D",
        type=int,
        help="Projective support window for search tensors; default is 4*max_depth+1",
    )
    parser.add_argument(
        "--checkpoint",
        help="Model checkpoint used for confusion, target_xent, or hybrid scoring",
    )
    parser.add_argument(
        "--score-type",
        choices=("confusion", "target_xent", "projlen", "hybrid"),
        default="confusion",
        help="Value to maximize during MCTS",
    )
    parser.add_argument("--device", default="auto", help="auto, cuda, cpu, cuda:0, ...")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--ucb-c", type=float, default=1.41421356237, help="UCB exploration constant")
    parser.add_argument(
        "--rollout-depth",
        type=int,
        default=0,
        help="Number of random suffixes appended after expansion before evaluating/backing up",
    )
    parser.add_argument(
        "--rollout-value",
        choices=("final", "max", "mean"),
        default="max",
        help="How to convert a rollout trajectory into the scalar value backed up through the tree",
    )
    parser.add_argument(
        "--score-chunk-size",
        type=int,
        default=8192,
        help="How many tensors to score per model-forward chunk",
    )
    parser.add_argument("--topk-save", type=int, default=50, help="How many best evaluated states to save")
    parser.add_argument(
        "--save-kernel-hits",
        type=int,
        default=100,
        help="Maximum number of scalar identity/Delta Burau hits to keep in JSON output",
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=100,
        help="Print and save progress every N iterations; 0 disables progress logging",
    )
    parser.add_argument("--projlen-weight", type=float, default=1.0, help="Hybrid score projective-length weight")
    parser.add_argument("--confusion-weight", type=float, default=1.0, help="Hybrid score confusion weight")
    parser.add_argument("--out-json", help="Optional JSON path for the MCTS result")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.max_depth <= 0:
        raise ValueError("--max-depth must be positive")
    if args.iterations <= 0:
        raise ValueError("--iterations must be positive")
    if args.rollout_depth < 0:
        raise ValueError("--rollout-depth must be non-negative")
    if args.score_chunk_size <= 0:
        raise ValueError("--score-chunk-size must be positive")
    if args.topk_save <= 0:
        raise ValueError("--topk-save must be positive")
    if args.save_kernel_hits < 0:
        raise ValueError("--save-kernel-hits must be non-negative")
    if args.progress_interval < 0:
        raise ValueError("--progress-interval must be non-negative")

    search_D = args.search_D if args.search_D is not None else 4 * args.max_depth + 1
    config = MCTSConfig(
        p=args.p,
        max_depth=args.max_depth,
        iterations=args.iterations,
        search_D=search_D,
        checkpoint=args.checkpoint,
        score_type=args.score_type,
        device=args.device,
        seed=args.seed,
        ucb_c=args.ucb_c,
        rollout_depth=args.rollout_depth,
        rollout_value=args.rollout_value,
        score_chunk_size=args.score_chunk_size,
        topk_save=args.topk_save,
        save_kernel_hits=args.save_kernel_hits,
        progress_interval=args.progress_interval,
        out_json=args.out_json,
        projlen_weight=args.projlen_weight,
        confusion_weight=args.confusion_weight,
    )
    result = run_mcts_search(config)
    if args.out_json:
        from pathlib import Path

        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
