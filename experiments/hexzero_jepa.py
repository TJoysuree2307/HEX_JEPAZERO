from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agents.HexZero.HexZeroAgent import DEFAULT_WEIGHTS, _load_model_from_checkpoint
from agents.HexZero.model import interior_masked_mean_max
from experiments.evaluation import evaluate
from experiments.self_play import SIZE, SWAP, opening_schedule
from experiments.self_play_data import load_or_collect_data, split_games


HORIZONS = (2, 6) #2-ply, 6-ply


@dataclass(frozen=True)
class ExperimentConfig:
    output: Path = Path("runs/hexzero_jepa")
    checkpoint: Path = DEFAULT_WEIGHTS
    games: int = 24
    validation_games: int = 0
    diverse_openings: bool = False
    collect_sims: int = 24
    eval_sims: int = 40
    pairs: int = 6
    epochs: int = 2
    batch: int = 32
    seed: int = 4281
    lr: float = 0.00003
    aux_weight: float = 0.25
    resume: bool = False


class Predictors(nn.Module):
    def __init__(self, channels, horizons=HORIZONS):
        super().__init__()
        self.horizons = horizons
        local_horizon, global_horizon = horizons
        self.local = nn.Sequential(
            nn.Conv2d(channels + local_horizon, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, channels, 1),
        )
        self.global_conv = nn.Sequential(
            nn.Conv2d(channels + global_horizon, 64, 3, padding=1), nn.ReLU(),
        )
        self.global_head = nn.Linear(128, channels * 2)


def action_planes(data, indices, horizon):
    """
    Turns next few moves from training pos to 11x11 grids for JEPA
    Each grid has 1 at move's square and 0 everywhere else
    Also flips row and column coords for blue
    """
    step_indices = np.minimum(
        indices[:, None] + np.arange(horizon), data["game_ends"][indices, None],
    )
    actions = data["actions"][step_indices]
    transposed = (actions % SIZE) * SIZE + actions // SIZE
    actions = np.where(
        (data["sides"][indices, None] == 1) & (actions != SWAP),
        transposed, actions,
    )
    return encode_actions(actions, horizon)


def encode_actions(actions, horizon):
    """
    Final conversion from move ID to 11x11 grids
    Since swap occupies no cell, we just make grid full of ones
    """
    planes = F.one_hot(torch.from_numpy(actions), SWAP + 1).float()
    return (planes[..., :SWAP] + planes[..., SWAP:]).reshape(-1, horizon, SIZE, SIZE)


def watch_features(model):
    """
    Registers 2 forward hooks:
    local which comes from middle block (used by 2ply)
    global_map which comes from final trunk batch norm and relu (used by 6ply)
    """
    features = {}
    model.blocks[len(model.blocks) // 2 - 1].register_forward_hook(
        lambda _module, _inputs, out: features.update(local=out[:, :, 1:-1, 1:-1])
    )
    model.trunk_bn.register_forward_hook(
        lambda _module, _inputs, out: features.update(global_map=out.relu())
    )
    return features


def latent_loss(predictors, online, target, target_features, data, indices):
    """
    Measures how well JEPA predicts future board features
    At 2 plies, compares spatial features from middle of network
    At 6 plies, compares pooled features from final trunk
    error = 1-cos_sim (matching feature directions give loss near 0)
    """
    losses = []

    for horizon in predictors.horizons:
        active = indices + horizon <= data["game_ends"][indices]
        members = np.flatnonzero(active)
        boards = data["states"][indices[active] + horizon]
        moves = action_planes(data, indices[active], horizon)

        if f"branch_actions_{horizon}" in data:
            branches = data[f"branch_actions_{horizon}"][indices]
            examples, lanes = np.where(branches[:, :, 0] >= 0)
            fallback = ~np.isin(members, examples)
            boards = np.concatenate((boards[fallback], data[f"branch_states_{horizon}"][indices[examples], lanes]))
            moves = torch.cat((moves[fallback], encode_actions(branches[examples, lanes], horizon)))
            members = np.concatenate((members[fallback], examples))

        if not len(members):
            continue


        device = next(target.parameters()).device
        future = torch.from_numpy(boards).to(device=device, dtype=torch.float32)
        moves = moves.to(device)
        members = torch.from_numpy(members).to(device)


        with torch.no_grad():
            target(future)

        if horizon == predictors.horizons[0]:
            pred = predictors.local(torch.cat((online["local"].index_select(0, members), moves), dim=1))
            expected = target_features["local"]

        else:
            global_map = online["global_map"].index_select(0, members)[:, :, 1:-1, 1:-1]
            mask = future[:, 2:3, 1:-1, 1:-1]
            hidden = predictors.global_conv(torch.cat((global_map, moves), dim=1))
            pred = predictors.global_head(interior_masked_mean_max(hidden, mask))
            expected = interior_masked_mean_max(target_features["global_map"], future[:, 2:3])
        losses.append(1 - F.cosine_similarity(pred, expected, dim=1).mean())
    return sum(losses) / len(losses) if losses else 0.0


def supervised_losses(model, data, indices, *, ranking=False):
    """
    Trains policy and value heads using targets from self-play
    policy loss -> cross entropy
    value loss -> squared error
    optional ranking penalty (encourages model to score preferred move above another)
    ranking penalty not used in validation
    """
    device = next(model.parameters()).device
    x = torch.from_numpy(data["states"][indices]).to(device=device, dtype=torch.float32)
    policy = torch.from_numpy(data["policies"][indices]).to(device)
    value = torch.from_numpy(data["values"][indices]).to(device)
    logits, estimates = model(x)
    policy_sum = -(policy * logits.log_softmax(dim=1)).sum()

    if ranking and "rank_moves" in data:
        moves = data["rank_moves"][indices]
        valid = moves[:, 0] >= 0
        if valid.any():
            members = torch.from_numpy(np.flatnonzero(valid)).to(device)
            pairs = torch.from_numpy(moves[valid]).to(device)
            scores = logits.index_select(0, members).gather(1, pairs)
            policy_sum = policy_sum + 0.1 * F.softplus(scores[:, 1] - scores[:, 0]).sum()

    return policy_sum, policy.sum(), F.mse_loss(estimates[:, 0], value, reduction="sum")


@torch.no_grad()
def validate(model, data, indices, batch):
    totals = np.zeros(3)

    for offset in range(0, len(indices), batch):
        totals += [float(part) for part in supervised_losses(model, data, indices[offset:offset + batch])]
    
    return [float(totals[0] / max(1, totals[1])), float(totals[2] / len(indices))]


def single_save(payload, path):
    temporary = path.with_suffix(".tmp.pt")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(initial_path, data, args, *, jepa, training=None, validation=None):
    """
    Fine-tunes one model variant at a time:
    with jepa=false, only trains policy-value heads
    with jepa=true, adds aux_weight*latent_loss and jepa learns through backprop
    """
    torch.manual_seed(args.seed)
    device = torch.device(getattr(args, "device", "cpu"))
    model = _load_model_from_checkpoint(initial_path).to(device)
    parameters = list(model.parameters())

    if jepa:
        target = deepcopy(model).requires_grad_(False)
        online_features = watch_features(model)
        target_features = watch_features(target)
        predictors = Predictors(model.config.channels, getattr(args, "horizons", HORIZONS)).to(device)
        parameters.extend(predictors.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, foreach=False if device.type != "cpu" else None)
    rng = np.random.default_rng(args.seed)
    name = "jepa" if jepa else "policy_value"
    progress_path = args.output / f"{name}_progress.pt"
    history = []

    if training is None:
        training = np.arange(len(data["states"]))

    if progress_path.exists():
        progress = torch.load(progress_path, map_location="cpu", weights_only=False)
        model.load_state_dict(progress["model_state_dict"])
        optimizer.load_state_dict(progress["optimizer"])
        rng.bit_generator.state = progress["rng"]
        history = progress["history"]

        if jepa:
            target.load_state_dict(progress["target"])
            predictors.load_state_dict(progress["predictors"])

    for epoch in range(len(history), args.epochs):
        totals = []
        order = rng.permutation(training) 
        for offset in range(0, len(order), args.batch):
            indices = order[offset:offset + args.batch]
            policy_sum, policy_count, value_sum = supervised_losses(model, data, indices, ranking=True)
            loss_policy = policy_sum / policy_count.clamp_min(1)
            loss_value = value_sum / len(indices)
            auxiliary = 0.0
            if jepa:
                auxiliary = latent_loss(predictors, online_features, target, target_features, data, indices)
            optimizer.zero_grad(set_to_none=True)
            (loss_policy + loss_value + args.aux_weight * auxiliary).backward()
            optimizer.step()

            if jepa:
                with torch.no_grad():
                    if device.type == "cpu":
                        torch._foreach_lerp_(list(target.parameters()), list(model.parameters()), 0.01)
                    else:
                        for target_param, param in zip(target.parameters(), model.parameters()):
                            target_param.lerp_(param, 0.01)
            totals.append((float(loss_policy.detach()), float(loss_value.detach()),
                           float(auxiliary.detach()) if isinstance(auxiliary, torch.Tensor) else auxiliary))
        metrics = dict(epoch=epoch + 1, training=np.mean(totals, axis=0).tolist())
        if validation is not None and len(validation):
            metrics["validation"] = validate(model, data, validation, args.batch)
        history.append(metrics)
        progress = dict(history=history, optimizer=optimizer.state_dict(),
                        model_state_dict=model.state_dict(), rng=rng.bit_generator.state)
        if jepa:
            progress.update(target=target.state_dict(), predictors=predictors.state_dict())
        single_save(progress, progress_path)
        if epoch + 1 in getattr(args, "save_epochs", ()):
            single_save({"model_config": model.config.to_dict(), "model_state_dict": model.state_dict()},
                        args.output / f"{name}_epoch{epoch + 1}.pt")
        (args.output / f"{name}_metrics.json").write_text(json.dumps(history, indent=2))
        print(f"{name} {metrics}", flush=True)
    single_save(
        {"model_config": model.config.to_dict(), "model_state_dict": model.state_dict()},
        args.output / f"{name}.pt",
    )


def prepare_run(config):
    """
    Creates output dir and saves exp config in settings.json
    """
    config.output.mkdir(parents=True, exist_ok=config.resume)
    settings_path = config.output / "settings.json"
    settings = asdict(config)
    del settings["output"], settings["resume"]
    settings["checkpoint"] = str(config.checkpoint)
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("resume settings must match the existing run")
    settings_path.write_text(json.dumps(settings, indent=2))


def main():
    config = ExperimentConfig()
    collection_openings, evaluation_openings = opening_schedule(config)
    prepare_run(config)

    torch.set_num_threads(4)
    original = _load_model_from_checkpoint(config.checkpoint)
    data = load_or_collect_data(original, config, collection_openings)
    training, validation = split_games(data, config.validation_games, config.seed)
    print(f"Training positions: {len(training)}. Validation positions: {len(validation)}.", flush=True)
    models = {"original": original}
    for jepa, name in ((False, "policy_value"), (True, "jepa")):
        path = config.output / f"{name}.pt"
        if not path.exists():
            train(config.checkpoint, data, config, jepa=jepa, training=training, validation=validation)
        models[name] = _load_model_from_checkpoint(path)
    evaluate(models, config, evaluation_openings)


if __name__ == "__main__":
    main()
