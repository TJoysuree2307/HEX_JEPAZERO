import json
from time import perf_counter

import numpy as np

from agents.HexZero.HexZeroAgent import DEFAULT_SWAP_BOOK, HexZeroAgent, _MCTSTree, board_to_fast_hex
from src.Board import Board
from src.Colour import Colour
from src.Move import Move


SIZE = 11
SWAP = SIZE * SIZE


class RecordingTree(_MCTSTree):
    visits = ()

    def select_move(self, temperature, rng):
        self.visits = tuple(
            (child.move, child.visits) for child in self.root.children or ()
        )
        return super().select_move(temperature, rng)


def play(models, seed, sims, *, collect=False, seconds=None, opening=None,
         agent_factory=HexZeroAgent):
    
    agents = [
        agent_factory(
            colour, shared_model=model, seed=seed + colour.value, sims=sims,
            move_time_seconds=seconds, early_stop=seconds is not None,
            opening_temp_plies=12 if collect else 0,
            opening_temperature=0.8,
        )
        for colour, model in zip(Colour, models)
    ]

    if collect:
        for agent in agents:
            agent._tree = RecordingTree(c_puct=1.5, fpu_reduction=0.25)

    board = Board(SIZE)
    opponent_move = None
    records = []
    times = [0.0, 0.0]

    for ply in range(SWAP + 1):
        side = ply % 2
        colour = Colour(side)
        agent = agents[side]
        if collect:
            agent._tree.visits = ()

        start = perf_counter()
        prefix = opening if isinstance(opening, (tuple, list)) else (opening,)
        forced = prefix[ply] if ply < len(prefix) else None
        move = (Move(*divmod(forced, SIZE)) if forced is not None
                else agent.make_move(ply + 1, board, opponent_move))
        times[side] += perf_counter() - start
        action = SWAP if move.is_swap() else move.x * SIZE + move.y

        if collect:
            fast_board, _ = board_to_fast_hex(board, colour)
            state = agent._states_np[0].copy()
            fast_board.encode_canonical_into(state)
            policy = np.zeros(SWAP, dtype=np.float32)

            for index, visits in agent._tree.visits:
                row, col = divmod(index, SIZE)
                canonical = col * SIZE + row if fast_board.current_player else index
                policy[canonical] = visits

            if not policy.any() and action != SWAP:
                policy[move.y * SIZE + move.x if side else action] = 1
                
            if policy.any():
                policy /= policy.sum()
            records.append((state, policy, action, side))

        if move.is_swap():
            if ply != 1:
                raise ValueError(f"Illegal swap at ply {ply}")
            board.swap_opening()

        else:
            if not (0 <= move.x < SIZE and 0 <= move.y < SIZE):
                raise ValueError(f"Out-of-bounds move {move}")
            
            if board.tiles[move.x][move.y].colour is not None:
                raise ValueError(f"Occupied move {move}")
            board.set_tile_colour(move.x, move.y, colour)

            if board.has_ended(colour):
                return side, records, times
            
        opponent_move = move
    raise RuntimeError("Hex game ended without a winner")


def opening_options():
    entries = json.loads(DEFAULT_SWAP_BOOK.read_text())["moves"]
    ranked = sorted((abs(row["value_p0"]), int(move), row["value_p0"] > 0)
                    for move, row in entries.items())
    
    return [(move, swap) for _, move, swap in ranked if move <= SWAP - 1 - move]


def opening_schedule(args):

    if not args.diverse_openings:
        return [None] * args.games, [None] * args.pairs
    
    options = opening_options()
    groups = [[move for move, swap in options if swap == choice] for choice in (False, True)]
    evaluation_counts = ((args.pairs + 1) // 2, args.pairs // 2)

    if any(len(group) <= count for group, count in zip(groups, evaluation_counts)):
        raise ValueError("too many evaluation openings to reserve separate collection openings")
    
    evaluation = [groups[i % 2][i // 2] for i in range(args.pairs)]
    collection = [[move for move in moves if move not in evaluation][:16] for moves in groups]
    rng = np.random.default_rng(args.seed)
    openings = [int(rng.choice(collection[i % 2])) for i in range(args.games)]

    return openings, evaluation
