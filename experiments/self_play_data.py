import numpy as np

from experiments.self_play import play


def collect_data(model, args, openings=None):
    states, policies, values, actions, sides, game_ends = [], [], [], [], [], []
    game_dir = args.output / "games"
    game_dir.mkdir(exist_ok=True)
    for game in range(args.games):
        path = game_dir / f"{game:04d}.npz"
        if path.exists():
            with np.load(path) as saved:
                game_states, game_policies, game_values, game_actions, game_sides = (
                    saved[key] for key in ("states", "policies", "values", "actions", "sides")
                )
        else:
            opening = None if openings is None else openings[game]
            winner, records, _ = play(
                (model, model), args.seed + game * 2, args.collect_sims,
                collect=True, opening=opening,
            )
            game_states, game_policies, game_actions, game_sides = map(np.asarray, zip(*records))
            game_states = game_states.astype(np.uint8)
            game_values = np.where(game_sides == winner, 1.0, -1.0).astype(np.float32)
            temporary = path.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, states=game_states, policies=game_policies,
                                values=game_values, actions=game_actions, sides=game_sides)
            temporary.replace(path)
            if (game + 1) % 10 == 0 or game + 1 == args.games:
                print(f"Self-play {game + 1}/{args.games}", flush=True)
        states.extend(game_states)
        policies.extend(game_policies)
        values.extend(game_values)
        actions.extend(game_actions)
        sides.extend(game_sides)
        game_ends.extend([len(states) - 1] * len(game_states))
    return {
        "states": np.asarray(states, dtype=np.uint8),
        "policies": np.asarray(policies),
        "values": np.asarray(values, dtype=np.float32),
        "actions": np.asarray(actions),
        "sides": np.asarray(sides),
        "game_ends": np.asarray(game_ends),
    }


def split_games(data, count, seed):
    ends = np.unique(data["game_ends"])
    if not 0 <= count < len(ends):
        raise ValueError("validation_games must leave at least one game for training")
    
    held_out = np.random.default_rng(seed).choice(ends, count, replace=False)
    validation = np.isin(data["game_ends"], held_out)
    return np.flatnonzero(~validation), np.flatnonzero(validation)


def load_or_collect_data(model, config, openings):
    data_path = config.output / "self_play.npz"
    if data_path.exists():
        with np.load(data_path) as archive:
            return dict(archive)

    data = collect_data(model, config, openings)
    temporary = data_path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **data)
    temporary.replace(data_path)
    return data
