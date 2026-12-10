from __future__ import annotations

from collections import deque
import json
import math
import os
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from agents.HexZero.model import HexZeroNet, ModelConfig, build_fast_cpu_model
from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move

_AGENT_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = _AGENT_DIR / "hex11_100k.pt"
DEFAULT_SWAP_BOOK = _AGENT_DIR / "swap_book_11x11.json"

_HEX_DR_DC: tuple[tuple[int, int], ...] = (
    (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0),
)

# Cached board geometry per board size N:
#(neighbors_tuple, transpose_idx_tuple, v_top, v_bot, v_left, v_right)
_GEOMETRY_CACHE: dict[
    int,
    tuple[tuple[tuple[int, ...], ...], tuple[int, ...], int, int, int, int],
] = {}


def _get_geometry(
    n: int,
) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...], int, int, int, int]:
    geom = _GEOMETRY_CACHE.get(n)
    if geom is not None:
        return geom
    n2 = n * n
    neighbors: list[tuple[int, ...]] = []
    transpose_idx: list[int] = [0] * n2
    for r in range(n):
        row_off = r * n
        for c in range(n):
            idx = row_off + c
            transpose_idx[idx] = c * n + r
            nbrs = []
            for dr, dc in _HEX_DR_DC:
                nr = r + dr
                nc = c + dc
                if 0 <= nr < n and 0 <= nc < n:
                    nbrs.append(nr * n + nc)
            neighbors.append(tuple(nbrs))
    geom = (tuple(neighbors), tuple(transpose_idx), n2, n2 + 1, n2 + 2, n2 + 3)
    _GEOMETRY_CACHE[n] = geom
    return geom


class _FastHexBoard:
    """Lightweight pure-Python Hex board with Union-Find win detection & canonical encoding.

    Matches `hexzero/cpp/hex_board.hpp` bit-for-bit:
      - Player 0 (Red, stone=1): connects Top (r=0) <-> Bottom (r=n-1)
      - Player 1 (Blue, stone=2): connects Left (c=0) <-> Right (c=n-1)
    """

    __slots__ = (
        "n", "n2", "cells", "parent", "rank", "ply", "current_player", "winner",
        "_neighbors", "_v_top", "_v_bot", "_v_left", "_v_right",
    )

    def __init__(self, n: int = 11, *, _empty: bool = False) -> None:
        self.n = n
        n2 = n * n
        self.n2 = n2
        neighbors, _, v_top, v_bot, v_left, v_right = _get_geometry(n)
        self._neighbors = neighbors
        self._v_top = v_top
        self._v_bot = v_bot
        self._v_left = v_left
        self._v_right = v_right

        if not _empty:
            self.cells = bytearray(n2)
            self.parent = list(range(n2 + 4))
            self.rank = [0] * (n2 + 4)
            self.ply = 0
            self.current_player = 0
            self.winner = -1

    def copy(self) -> "_FastHexBoard":
        b = _FastHexBoard(self.n, _empty=True)
        b.cells = bytearray(self.cells)
        b.parent = self.parent.copy()
        b.rank = self.rank.copy()
        b.ply = self.ply
        b.current_player = self.current_player
        b.winner = self.winner
        return b

    def _uf_find(self, x: int) -> int:
        parent = self.parent

        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _uf_unite(self, a: int, b: int) -> None:
        parent = self.parent
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]

        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]

        if a == b:
            return
        
        rank = self.rank
        ra = rank[a]
        rb = rank[b]

        if ra < rb:
            parent[a] = b
        elif ra > rb:
            parent[b] = a
        else:
            parent[b] = a
            rank[a] = ra + 1

    def is_legal(self, idx: int) -> bool:
        return self.winner == -1 and 0 <= idx < self.n2 and self.cells[idx] == 0

    def is_legal_rc(self, r: int, c: int) -> bool:
        return (
            self.winner == -1
            and 0 <= r < self.n
            and 0 <= c < self.n
            and self.cells[r * self.n + c] == 0
        )

    def legal_moves(self) -> list[int]:
        if self.winner != -1:
            return []
        
        cells = self.cells
        return [i for i in range(self.n2) if cells[i] == 0]

    def play_unchecked(self, idx: int) -> None:
        n = self.n
        r = idx // n
        c = idx - r * n
        cp = self.current_player
        stone = cp + 1
        cells = self.cells
        cells[idx] = stone

        if cp == 0:
            if r == 0:
                self._uf_unite(idx, self._v_top)
            if r == n - 1:
                self._uf_unite(idx, self._v_bot)
        else:
            if c == 0:
                self._uf_unite(idx, self._v_left)
            if c == n - 1:
                self._uf_unite(idx, self._v_right)

        for nidx in self._neighbors[idx]:
            if cells[nidx] == stone:
                self._uf_unite(idx, nidx)

        if cp == 0:
            if self._uf_find(self._v_top) == self._uf_find(self._v_bot):
                self.winner = 0
        else:
            if self._uf_find(self._v_left) == self._uf_find(self._v_right):
                self.winner = 1

        self.ply += 1
        self.current_player = cp ^ 1

    def encode_canonical_into(self, out_3d: np.ndarray) -> None:
        """Write canonical interior stone planes into pre-bordered `[3, N+2, N+2]` array."""
        n = self.n
        arr = np.frombuffer(self.cells, dtype=np.uint8).reshape(n, n)

        if self.current_player == 0:
            out_3d[0, 1:-1, 1:-1] = arr == 1
            out_3d[1, 1:-1, 1:-1] = arr == 2
        else:
            arr_t = arr.T
            out_3d[0, 1:-1, 1:-1] = arr_t == 2
            out_3d[1, 1:-1, 1:-1] = arr_t == 1


def _find_one_move_connection(hb: _FastHexBoard, player: int) -> int | None:
    """Return an empty cell index `(r * n + c)` completing a winning chain for `player`, or None.

    Gated by `stone_count >= n - 1` so the first ~19 plies on 11x11 return None in ~1 us.
    """
    n = hb.n
    stone = player + 1
    cells = hb.cells
    if cells.count(stone) < n - 1:
        return None

    neighbors = hb._neighbors

    def _reach(starts):
        vis = bytearray(hb.n2)
        q: deque[int] = deque()
        for idx in starts:
            if cells[idx] == stone and not vis[idx]:
                vis[idx] = 1
                q.append(idx)
        while q:
            u = q.popleft()
            for v in neighbors[u]:
                if cells[v] == stone and not vis[v]:
                    vis[v] = 1
                    q.append(v)
        return vis

    if player == 0:
        reach_a = _reach(list(range(n)))
        reach_b = _reach(list(range((n - 1) * n, n * n)))
    else:
        reach_a = _reach([r * n for r in range(n)])
        reach_b = _reach([r * n + (n - 1) for r in range(n)])

    n_minus_1 = n - 1
    for idx in range(hb.n2):
        if cells[idx] != 0:
            continue
        if player == 0:
            r = idx // n
            touches_a = r == 0
            touches_b = r == n_minus_1
        else:
            c = idx % n
            touches_a = c == 0
            touches_b = c == n_minus_1
        for nidx in neighbors[idx]:
            if reach_a[nidx]:
                touches_a = True
            if reach_b[nidx]:
                touches_b = True
        if touches_a and touches_b:
            return idx
    return None


class _MCTSNode:
    """Compact pure-Python MCTS node using Convention A (value from node's player-to-move)."""

    __slots__ = (
        "move", "prior", "value_sum", "visits", "virtual_loss",
        "parent", "children", "is_terminal", "terminal_val",
    )

    def __init__(self, move: int = -1, prior: float = 0.0, parent: "_MCTSNode | None" = None) -> None:
        self.move = move
        self.prior = prior
        self.value_sum = 0.0
        self.visits = 0
        self.virtual_loss = 0
        self.parent = parent
        self.children: list[_MCTSNode] | None = None
        self.is_terminal = False
        self.terminal_val = 0.0


class _MCTSTree:
    """Batched PUCT MCTS with FPU, virtual loss, O(1) subtree reuse, and exact early stop."""

    def __init__(self, c_puct: float = 1.5, fpu_reduction: float = 0.25) -> None:
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        self.root = _MCTSNode()

    def reset(self) -> None:
        self.root = _MCTSNode()

    def advance_root(self, real_move: int) -> bool:
        children = self.root.children
        if children:
            for ch in children:
                if ch.move == real_move:
                    if ch.children is not None and ch.visits > 0:
                        ch.parent = None
                        ch.virtual_loss = 0
                        self.root = ch
                        return True
                    break
        self.root = _MCTSNode()
        return False

    def select_leaf(self, root_board):
        """Descend tree via PUCT + FPU + Virtual Loss.

        Returns `(leaf_node, leaf_board, is_terminal)`:
          - Terminal leaf: immediately backed up without virtual loss; returns `(node, None, True)`.
          - Duplicate pending leaf (`virtual_loss > 0`): returns `(None, None, False)`.
          - Expandable leaf: applies `virtual_loss += 1` along path; returns `(node, board, False)`.
        """
        board = root_board.copy()
        cur = self.root
        path: list[_MCTSNode] = [cur]
        c_puct = self.c_puct
        fpu_red = self.fpu_reduction
        sqrt = math.sqrt

        while cur.children is not None and not cur.is_terminal and len(cur.children) > 0:
            pv = (cur.value_sum / cur.visits) if cur.visits > 0 else 0.0
            fpu = pv - fpu_red
            if fpu < -1.0:
                fpu = -1.0
            pn = cur.visits + cur.virtual_loss
            if pn < 1:
                pn = 1
            c_sqrt_n = c_puct * sqrt(pn)

            best_ch = cur.children[0]
            best_score = -1e30
            for ch in cur.children:
                n_eff = ch.visits + ch.virtual_loss
                if n_eff == 0:
                    q = fpu
                else:
                    q = (-ch.value_sum - ch.virtual_loss) / n_eff
                score = q + c_sqrt_n * ch.prior / (1.0 + n_eff)
                if score > best_score:
                    best_score = score
                    best_ch = ch

            cur = best_ch
            path.append(cur)
            board.play_unchecked(cur.move)

        if cur.is_terminal or board.winner != -1:
            tv = 1.0 if board.winner == board.current_player else -1.0
            cur.is_terminal = True
            cur.terminal_val = tv
            v = tv
            node: _MCTSNode | None = cur
            while node is not None:
                node.visits += 1
                node.value_sum += v
                v = -v
                node = node.parent
            return cur, None, True

        if cur.virtual_loss > 0:
            return None, None, False

        for node in path:
            node.virtual_loss += 1
        return cur, board, False

    def expand_and_backup(self,
        leaf: _MCTSNode,
        leaf_board: _FastHexBoard,
        canon_logits: np.ndarray,
        v_leaf: float,
    ):
        if leaf.children is None and leaf_board.winner == -1:
            n = leaf_board.n
            n2 = leaf_board.n2
            cells = leaf_board.cells
            cp = leaf_board.current_player
            _, transpose_idx, _, _, _, _ = _get_geometry(n)

            legal: list[int] = []
            logits: list[float] = []
            max_lg = -1e30

            if cp == 0:
                for m in range(n2):
                    if cells[m] == 0:
                        lg = float(canon_logits[m])
                        legal.append(m)
                        logits.append(lg)
                        if lg > max_lg:
                            max_lg = lg
            else:
                for m in range(n2):
                    if cells[m] == 0:
                        lg = float(canon_logits[transpose_idx[m]])
                        legal.append(m)
                        logits.append(lg)
                        if lg > max_lg:
                            max_lg = lg

            num_legal = len(legal)
            if num_legal > 0:
                exp = math.exp
                probs = [exp(lg - max_lg) for lg in logits]
                s = sum(probs)
                if s > 0.0 and math.isfinite(s):
                    inv_s = 1.0 / s
                    leaf.children = [
                        _MCTSNode(legal[i], probs[i] * inv_s, leaf) for i in range(num_legal)
                    ]
                else:
                    inv_s = 1.0 / num_legal
                    leaf.children = [_MCTSNode(m, inv_s, leaf) for m in legal]
            else:
                leaf.children = []

        v = float(v_leaf)
        node: _MCTSNode | None = leaf
        while node is not None:
            if node.virtual_loss > 0:
                node.virtual_loss -= 1
            node.visits += 1
            node.value_sum += v
            v = -v
            node = node.parent

    def select_move(self, temperature: float, rng: np.random.Generator) -> int:
        children = self.root.children

        if not children:
            return -1

        if temperature <= 1e-3 or self.root.visits <= 1:
            best_v = -1
            best_p = -1.0
            best_moves: list[int] = []
            for ch in children:
                v = ch.visits
                p = ch.prior
                if v > best_v or (v == best_v and p > best_p + 1e-7):
                    best_v = v
                    best_p = p
                    best_moves = [ch.move]
                elif v == best_v and abs(p - best_p) <= 1e-7:
                    best_moves.append(ch.move)

            if len(best_moves) == 1:
                return best_moves[0]
            
            return best_moves[int(rng.integers(0, len(best_moves)))]

        inv_t = 1.0 / float(temperature)
        weights = [float(ch.visits) if abs(temperature - 1.0) < 1e-4 else (float(ch.visits) ** inv_t if ch.visits > 0 else 0.0) for ch in children]

        total = sum(weights)
        if total <= 0.0:
            return children[int(rng.integers(0, len(children)))].move
        
        r = float(rng.random()) * total
        acc = 0.0
        
        for ch, w in zip(children, weights):
            acc += w
            if r <= acc:
                return ch.move
        
        return children[-1].move


class _SwapBook:
    """Instant O(1) runtime lookup table for compiled 11x11 Hex swap rule."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.board_size: int = int(data["board_size"])
        self.entries: dict[int, dict[str, Any]] = {int(k): v for k, v in data["moves"].items()}
        self._sorted_fair: list[tuple[float, int]] = sorted(
            (abs(float(e["value_p0"])), idx) for idx, e in self.entries.items()
        )

    @classmethod
    def load(cls, path: str | Path) -> "_SwapBook":
        with open(path, "r", encoding="utf-8") as fh:
            return cls(json.load(fh))

    def should_swap(self, r: int, c: int, threshold: float = 0.0) -> bool:
        return float(self.entries[r * self.board_size + c]["value_p0"]) > threshold

    def choose_opening(
        self, top_k: int = 5, rng: np.random.Generator | None = None
    ) -> tuple[int, int]:
        k = max(1, min(top_k, len(self._sorted_fair)))
        candidates = [idx for _, idx in self._sorted_fair[:k]]
        if k == 1:
            chosen = candidates[0]
        else:
            gen = rng if rng is not None else np.random.default_rng()
            chosen = candidates[int(gen.integers(0, k))]
        return chosen // self.board_size, chosen % self.board_size

    def get_ply2_reply(self, r: int, c: int) -> tuple[int, int] | None:
        entry = self.entries.get(r * self.board_size + c)
        if entry is None:
            return None
        reply = entry.get("ply2_reply")
        if reply is None:
            return None
        return int(reply[0]), int(reply[1])


def _load_model_from_checkpoint(path: str | Path, device: str = "cpu") -> HexZeroNet:
    dev = torch.device(device)
    ckpt = torch.load(path, map_location=dev, weights_only=False)
    mcfg = ModelConfig.from_dict(ckpt.get("model_config", {}))
    model = HexZeroNet(mcfg).to(dev)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def board_to_fast_hex(board: Board, colour_to_move: Colour) -> tuple[_FastHexBoard, bool]:
    """Convert `src.Board.Board` to Red-first `_FastHexBoard`.

    Handles 2026 `swap_opening()` parity via Hex's exact transpose + colour-swap automorphism.
    Returns `(hb, swapped)`; if `swapped` is True, map virtual `(vr, vc)` -> `Move(vc, vr)`.
    """
    n = board.size
    red_stones: list[tuple[int, int]] = []
    blue_stones: list[tuple[int, int]] = []
    tiles = board.tiles
    for r in range(n):
        row = tiles[r]
        for c in range(n):
            col = row[c].colour
            if col == Colour.RED:
                red_stones.append((r, c))
            elif col == Colour.BLUE:
                blue_stones.append((r, c))

    n_red = len(red_stones)
    n_blue = len(blue_stones)
    swapped = (n_blue > n_red) or (
        n_blue == n_red and n_blue > 0 and colour_to_move == Colour.BLUE
    )

    if not swapped:
        v_red = red_stones
        v_blue = blue_stones
    else:
        v_red = [(c, r) for (r, c) in blue_stones]
        v_blue = [(c, r) for (r, c) in red_stones]

    if not (len(v_red) == len(v_blue) or len(v_red) == len(v_blue) + 1):
        raise ValueError(
            f"Unexpected stone counts after parity normalization: v_red={len(v_red)}, v_blue={len(v_blue)}"
        )

    hb = _FastHexBoard(n)
    for i in range(len(v_red)):
        r0, c0 = v_red[i]
        hb.play_unchecked(r0 * n + c0)
        if i < len(v_blue):
            r1, c1 = v_blue[i]
            hb.play_unchecked(r1 * n + c1)

    return hb, swapped


class HexZeroAgent(AgentBase):
    """Standalone pure-Python HexZero agent (`AgentBase` compliant)."""

    def __init__(
        self,
        colour: Colour,
        weights_path: str | Path = DEFAULT_WEIGHTS,
        swap_book_path: str | Path | None = DEFAULT_SWAP_BOOK,
        sims: int = 80,
        move_time_seconds: float | None = 0.20,
        leaves_per_tree: int = 4,
        opening_top_k: int = 5,
        opening_temp_plies: int = 0,
        opening_temperature: float = 0.35,
        device: str = "cpu",
        seed: int | None = None,
        shared_model: Any | None = None,
        shared_book: _SwapBook | None = None,
        early_stop: bool = True,
        fast_cpu_infer: bool = True,
        board_size: int = 11,
    ) -> None:
        super().__init__(colour)
        if device == "cpu" and shared_model is None:
            torch.set_num_threads(min(4, os.cpu_count() or 4))

        self.sims = sims
        self.move_time_seconds = move_time_seconds
        self.leaves_per_tree = max(1, leaves_per_tree)
        self.opening_top_k = opening_top_k
        self.opening_temp_plies = opening_temp_plies
        self.opening_temperature = opening_temperature
        self.early_stop = early_stop
        self.fast_cpu_infer = fast_cpu_infer
        self._device = torch.device(device)

        if shared_model is not None:
            self.model = shared_model
        else:
            self.model = _load_model_from_checkpoint(weights_path, device=device)

        if shared_book is not None:
            self.book: _SwapBook | None = shared_book
        elif swap_book_path is not None and Path(swap_book_path).exists():
            self.book = _SwapBook.load(swap_book_path)
        else:
            self.book = None

        rng_seed = int(seed) if seed is not None else int(np.random.randint(0, 2**31 - 1))
        self.rng = np.random.default_rng(rng_seed)

        self._board_size = 0
        self._tree = _MCTSTree(c_puct=1.5, fpu_reduction=0.25)
        self._last_cells: bytearray | None = None
        self._infer_model: Any = self.model
        self._use_channels_last = False
        self._states_tensor: torch.Tensor = torch.empty(0)
        self._states_np: np.ndarray = np.empty(0)
        self._x_cl: torch.Tensor | None = None
        self._setup_board_size(board_size)

    def _setup_board_size(self, board_size: int) -> None:
        self._board_size = board_size
        self._tree.reset()
        self._last_cells = None

        max_batch = max(16, self.leaves_per_tree)
        padded = board_size + 2
        # Pre-populate static border planes + Plane 2 interior mask once
        self._states_tensor = torch.zeros((max_batch, 3, padded, padded), dtype=torch.float32)
        self._states_tensor[:, 0, 0, 1:-1] = 1.0
        self._states_tensor[:, 0, -1, 1:-1] = 1.0
        self._states_tensor[:, 1, 1:-1, 0] = 1.0
        self._states_tensor[:, 1, 1:-1, -1] = 1.0
        self._states_tensor[:, 2, 1:-1, 1:-1] = 1.0
        self._states_np = self._states_tensor.numpy()

        self._use_channels_last = False
        self._x_cl = None
        self._infer_model = self.model

        if (
            self.fast_cpu_infer
            and self._device.type == "cpu"
            and isinstance(self.model, HexZeroNet)
        ):
            cache = getattr(self.model, "_hexzero_fast_cpu_cache", None)
            if cache is None:
                cache = {}
                setattr(self.model, "_hexzero_fast_cpu_cache", cache)
            key = (board_size, self.leaves_per_tree)
            fast_mod = cache.get(key)
            if fast_mod is None:
                fast_mod = build_fast_cpu_model(
                    self.model,
                    board_size=board_size,
                    leaves_per_tree=self.leaves_per_tree,
                    use_jit=True,
                    warmup=True,
                )
                cache[key] = fast_mod
            self._infer_model = fast_mod
            self._use_channels_last = True
            self._x_cl = torch.empty(
                (max_batch, 3, padded, padded), dtype=torch.float32
            ).to(memory_format=torch.channels_last)

    def _reset_search(self) -> None:
        self._tree.reset()
        self._last_cells = None

    @torch.inference_mode()
    def _eval_leaves(self, n_leaves: int) -> tuple[np.ndarray, np.ndarray]:
        if self._use_channels_last and self._x_cl is not None:
            buf = self._x_cl[:n_leaves]
            buf.copy_(self._states_tensor[:n_leaves])
            p_logits, values = self._infer_model(buf)
        else:
            x = self._states_tensor[:n_leaves].to(self._device)
            p_logits, values = self._infer_model(x, return_aux=False)
        return (
            np.ascontiguousarray(p_logits.detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(values.squeeze(-1).detach().cpu().numpy(), dtype=np.float32),
        )

    def _search_with_deadline(
        self,
        hb: _FastHexBoard,
        temperature: float,
        deadline: float,
    ) -> tuple[int, int]:
        n = hb.n
        tree = self._tree
        reused = False
        if self._last_cells is not None and len(self._last_cells) == hb.n2:
            prev = self._last_cells
            cur = hb.cells
            diff_idx = -1
            diff_count = 0
            for i in range(hb.n2):
                if cur[i] != prev[i]:
                    diff_count += 1
                    diff_idx = i
                    if diff_count > 1:
                        break
            if diff_count == 1 and prev[diff_idx] == 0:
                reused = tree.advance_root(diff_idx)
        if not reused:
            tree.reset()

        greedy = temperature <= 1e-3
        target_sims = self.sims
        max_guard = max(target_sims, 32) * 2
        leaves_per_wave = self.leaves_per_tree
        states_np = self._states_np

        while hb.winner == -1 and (
            tree.root.visits < target_sims or tree.root.children is None
        ):
            pending: list[tuple[_MCTSNode, _FastHexBoard]] = []
            term_guard = 0
            while len(pending) < leaves_per_wave and term_guard < max_guard:
                if tree.root.children is not None and tree.root.visits >= target_sims:
                    break
                leaf, leaf_board, is_term = tree.select_leaf(hb)
                if is_term:
                    term_guard += 1
                    continue
                if leaf is None or leaf_board is None:
                    break
                leaf_board.encode_canonical_into(states_np[len(pending)])
                pending.append((leaf, leaf_board))

            n_leaves = len(pending)
            if n_leaves == 0:
                break

            p_np, v_np = self._eval_leaves(n_leaves)
            for i, (leaf, leaf_board) in enumerate(pending):
                tree.expand_and_backup(leaf, leaf_board, p_np[i], float(v_np[i]))

            if self.early_stop and greedy:
                rv = tree.root.visits
                children = tree.root.children
                if rv >= 4 and children:
                    rem = max(0, target_sims - rv)
                    top1 = 0
                    top2 = 0
                    for ch in children:
                        v = ch.visits
                        if v >= top1:
                            top2 = top1
                            top1 = v
                        elif v > top2:
                            top2 = v
                    if top1 > top2 + rem:
                        break

            if self.move_time_seconds is not None and perf_counter() >= deadline:
                break

        mv = tree.select_move(temperature, self.rng)
        if mv < 0 or not hb.is_legal(mv):
            mv = hb.legal_moves()[0]

        tree.advance_root(mv)
        b_after = hb.copy()
        b_after.play_unchecked(mv)
        self._last_cells = b_after.cells
        return mv // n, mv % n

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        start = perf_counter()
        deadline = (
            start + self.move_time_seconds
            if self.move_time_seconds is not None
            else float("inf")
        )

        if board.size != self._board_size:
            self._setup_board_size(board.size)

        hb, swapped = board_to_fast_hex(board, self.colour)

        # 1. Instant O(1) SwapBook lookup for Turn 1 (Red opening) & Turn 2 (Blue swap/reply)
        if self.book is not None and self.book.board_size == board.size:
            if turn == 1 and not swapped and hb.ply == 0:
                r, c = self.book.choose_opening(top_k=self.opening_top_k, rng=self.rng)
                self._reset_search()
                return Move(r, c)
            if turn == 2 and not swapped and hb.ply == 1:
                stone_idx = -1
                for i in range(hb.n2):
                    if hb.cells[i] != 0:
                        stone_idx = i
                        break
                if stone_idx >= 0:
                    r0, c0 = stone_idx // hb.n, stone_idx % hb.n
                    if self.book.should_swap(r0, c0):
                        self._reset_search()
                        return Move(-1, -1)
                    reply = self.book.get_ply2_reply(r0, c0)
                    if reply is not None and hb.is_legal_rc(reply[0], reply[1]):
                        self._reset_search()
                        return Move(reply[0], reply[1])

        # 2. Instant <0.05 ms tactical checks: 1-move win or 1-move opponent threat block
        win_mv = _find_one_move_connection(hb, hb.current_player)
        if win_mv is not None:
            vr, vc = win_mv // hb.n, win_mv % hb.n
            self._reset_search()
            return Move(vc, vr) if swapped else Move(vr, vc)

        blk_mv = _find_one_move_connection(hb, hb.current_player ^ 1)
        if blk_mv is not None:
            vr, vc = blk_mv // hb.n, blk_mv % hb.n
            self._reset_search()
            return Move(vc, vr) if swapped else Move(vr, vc)

        # 3. Batched PUCT MCTS search (early-stopped & time-capped)
        tau = self.opening_temperature if turn <= self.opening_temp_plies else 0.0
        vr, vc = self._search_with_deadline(hb, temperature=tau, deadline=deadline)
        return Move(vc, vr) if swapped else Move(vr, vc)
