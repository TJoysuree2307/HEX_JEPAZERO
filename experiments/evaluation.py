import json

from experiments.self_play import play


def evaluate(models, args, openings=None):
    path = args.output / "results.json"
    results = json.loads(path.read_text()) if path.exists() else []
    completed = {(row["budget"], row["seed"], row["red"], row["blue"]) for row in results}
    openings = [None] * args.pairs if openings is None else openings
    for budget, sims, seconds in (
        ("fixed_simulations", args.eval_sims, None),
        ("standard_move_budget", 80, 0.20),
    ):
        for i, j in (("jepa", "original"), ("policy_value", "original"),
                              ("jepa", "policy_value")):
            for pair, opening in enumerate(openings):
                seed = args.seed + 10000 + pair * 2
                for sides in ((i, j), (j, i)):
                    if (budget, seed, *sides) in completed:
                        continue
                    winner, _, seconds_used = play(
                        tuple(models[name] for name in sides), seed, sims, seconds=seconds,
                        opening=opening,
                    )
                    result = dict(budget=budget, matchup=[i, j], red=sides[0],
                                  blue=sides[1], seed=seed, winner=sides[winner],
                                  move_seconds=seconds_used, opening=opening)
                    results.append(result)
                    print(result, flush=True)
                    temporary = path.with_suffix(".tmp.json")
                    temporary.write_text(json.dumps(results, indent=2))
                    temporary.replace(path)
