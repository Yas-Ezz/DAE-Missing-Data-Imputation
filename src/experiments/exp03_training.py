"""Configurable DAE training for exp03, preserving exp02's implementation."""
from time import perf_counter

import numpy as np
import torch
from torch import nn

from src.evaluation import reconstruction_errors
from src.models import ARCHITECTURES
from src.training import clone_weights, corrupt, model_input, predict, save_checkpoint, seed_training, update_best


class TunableDAE(nn.Module):
    def __init__(self, architecture, hidden, activation, dropout):
        super().__init__()
        original = ARCHITECTURES[architecture]
        self.mask_aware = original[0] == 46
        widths = (original[0], *hidden, 23)
        activate = {"ReLU": nn.ReLU, "LeakyReLU": nn.LeakyReLU, "Tanh": nn.Tanh}[activation]
        layers = []
        for i, (left, right) in enumerate(zip(widths, widths[1:])):
            layers.append(nn.Linear(left, right))
            if i < len(widths) - 2:
                layers.append(activate())
                if dropout:
                    layers.append(nn.Dropout(dropout))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def model_for(spec):
    return TunableDAE(spec["architecture"], spec["hidden"], spec["activation"], spec["dropout"])


def loss_components(prediction, targets, available, observed, objective, alpha=None):
    """Return separately normalized terms, their weights and eligible counts."""
    if objective == "full":
        groups = ((available, 1.0),)
    elif objective == "missing":
        groups = ((available & ~observed, 1.0),)
    elif objective == "hybrid" and alpha is not None and 0 < alpha < 1:
        groups = ((available & ~observed, alpha), (available & observed, 1 - alpha))
    else:
        raise ValueError("Invalid objective or hybrid alpha")
    terms = []
    for mask, weight in groups:
        picked = targets[mask]
        if picked.numel():
            error = nn.functional.mse_loss(prediction[mask], picked)
            terms.append((error, weight, picked.numel()))
        else:
            terms.append((None, weight, 0))
    return terms


def combined_loss(terms):
    """Renormalize weights over nonempty terms. A fully unsupervised batch is skipped."""
    present = [(value, weight) for value, weight, _ in terms if value is not None]
    if not present:
        return None
    return sum((value * weight for value, weight in present)) / sum(weight for _, weight in present)


def fit(spec, seed, train, availability, validation, mask, path, identity):
    seed_training(seed)
    model = model_for(spec)
    optimizer = torch.optim.Adam(model.parameters(), lr=spec["learning_rate"], weight_decay=spec["weight_decay"])
    state = {"identity": identity, "architecture": spec["architecture"], "spec": spec,
             "history": [], "best": None, "finished": False}
    if path.exists():
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["identity"] != identity or state["spec"] != spec:
            raise ValueError("Checkpoint fingerprint differs")
        if state["finished"]:
            return state
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
    available = torch.as_tensor(availability, dtype=torch.bool)
    values = torch.as_tensor(np.where(availability, train, np.nan), dtype=torch.float32)
    if not torch.isfinite(values[available]).all():
        raise ValueError("Nonfinite available targets")
    n_available = int(available.sum())
    for epoch in range(len(state["history"]) + 1, spec["max_epochs"] + 1):
        # Match exp02's batch and corruption stream for the same seed and batch size.
        generator = torch.Generator().manual_seed(seed * 100003 + epoch)
        # Separate dropout from corruption, with deterministic epoch-boundary replay.
        torch.manual_seed(seed * 100019 + epoch)
        started = perf_counter()
        model.train()
        totals, counts, weights = np.zeros(2), np.zeros(2, dtype=int), np.zeros(2)
        retained = updates = 0
        for rows in torch.randperm(len(values), generator=generator).split(spec["batch_size"]):
            eligible, target = available[rows], values[rows]
            observed = corrupt(eligible, spec["dynamic_rate"], generator)
            retained += int(observed.sum())
            optimizer.zero_grad(set_to_none=True)
            output = model(model_input(target, observed, model.mask_aware))
            terms = loss_components(output, target, eligible, observed, spec["objective"], spec["alpha"])
            loss = combined_loss(terms)
            if loss is None:
                continue
            if not loss.isfinite():
                raise ValueError(f"Nonfinite loss in epoch {epoch}")
            loss.backward()
            if not updates and not all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()):
                raise ValueError("Missing or nonfinite gradient")
            optimizer.step()
            updates += 1
            for j, (value, weight, count) in enumerate(terms):
                if count:
                    totals[j] += value.item() * count
                    counts[j] += count
                    weights[j] = weight
        if not updates:
            raise ValueError("No supervised batches in epoch")
        active = counts > 0
        training_loss = float(np.average(totals[active] / counts[active], weights=weights[active]))
        training_seconds = perf_counter() - started
        started = perf_counter()
        validation_score = reconstruction_errors(validation, predict(model, validation, mask, spec["batch_size"]), mask)
        validation_seconds = perf_counter() - started
        best, stop = update_best(model, state["best"], epoch, validation_score["rmse"], spec["patience"])
        state["history"].append({
            "epoch": epoch, "train_mse": training_loss, "validation_rmse": validation_score["rmse"],
            "validation_mae": validation_score["mae"], "train_seconds": training_seconds,
            "validation_seconds": validation_seconds, "dynamic_rate": 1 - retained / n_available,
            "combined_missing_rate": 1 - retained / values.numel(),
            "eligible_targets": n_available, "objective_component_counts": counts[active].tolist(),
        })
        state.update(best=best, finished=stop or epoch == spec["max_epochs"],
                     stop_reason="patience" if stop else "max_epochs" if epoch == spec["max_epochs"] else None,
                     model=clone_weights(model), optimizer=optimizer.state_dict())
        save_checkpoint(path, state)
        if state["finished"]:
            break
    return state

