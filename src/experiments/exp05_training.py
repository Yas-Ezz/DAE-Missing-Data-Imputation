"""Dimension-aware DAE with the frozen hybrid objective and resumable training."""
from time import perf_counter

import numpy as np
import torch
from torch import nn

from src.evaluation import reconstruction_errors
from src.experiments.exp03_training import loss_components, combined_loss
from src.training import clone_weights, corrupt, model_input, predict, save_checkpoint, seed_training, update_best


class SensorDAE(nn.Module):
    mask_aware = True

    def __init__(self, widths, dropout):
        super().__init__()
        if widths[0] != 2 * widths[-1] or len(widths) < 3:
            raise ValueError("DAE requires values and mask as inputs")
        self.widths = tuple(widths)
        layers = []
        for i, (left, right) in enumerate(zip(widths, widths[1:])):
            layers.append(nn.Linear(left, right))
            if i < len(widths) - 2:
                layers.append(nn.ReLU())
                if dropout:
                    layers.append(nn.Dropout(dropout))
        self.network = nn.Sequential(*layers)

    def forward(self, values):
        return self.network(values)


def fit_sensor(spec, seed, train, available, validation, validation_mask, path, signature):
    seed_training(seed)
    model = SensorDAE(spec["widths"], spec["dropout"])
    optimizer = torch.optim.Adam(model.parameters(), lr=spec["learning_rate"], weight_decay=spec["weight_decay"])
    state = {"signature": signature, "spec": spec, "history": [], "best": None, "finished": False}
    if path.exists():
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["signature"] != signature or state["spec"] != spec:
            raise ValueError("Gas Sensor checkpoint configuration changed")
        if state["finished"]:
            return state
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
    observed = torch.as_tensor(available, dtype=torch.bool)
    target = torch.as_tensor(np.where(available, train, np.nan), dtype=torch.float32)
    if not torch.isfinite(target[observed]).all():
        raise ValueError("Available training targets must be finite in float32")
    n_available = int(observed.sum())
    for epoch in range(len(state["history"]) + 1, spec["max_epochs"] + 1):
        generator = torch.Generator().manual_seed(seed * 100003 + epoch)
        torch.manual_seed(seed * 100019 + epoch)
        start = perf_counter()
        model.train()
        retained = 0
        counts, sums = np.zeros(2, dtype=int), np.zeros(2)
        for number, rows in enumerate(torch.randperm(len(train), generator=generator).split(spec["batch_size"])):
            eligible = observed[rows]
            mask = corrupt(eligible, spec["dynamic_rate"], generator)
            retained += int(mask.sum())
            values = target[rows]
            optimizer.zero_grad(set_to_none=True)
            outputs = model(model_input(values, mask, True))
            components = loss_components(outputs, values, eligible, mask, "hybrid", .8)
            loss = combined_loss(components)
            if loss is None or not loss.isfinite():
                raise ValueError("Missing or nonfinite loss")
            loss.backward()
            if not number and not all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()):
                raise ValueError("Missing or nonfinite gradient")
            optimizer.step()
            for i, (value, _, count) in enumerate(components):
                if count:
                    counts[i] += count
                    sums[i] += value.item() * count
        training_seconds = perf_counter() - start
        start = perf_counter()
        values = predict(model, validation, validation_mask, spec["batch_size"])
        scores = reconstruction_errors(validation, values, validation_mask)
        validation_seconds = perf_counter() - start
        best, stop = update_best(model, state["best"], epoch, scores["rmse"], spec["patience"])
        active = counts > 0
        loss = float(np.average(sums[active] / counts[active], weights=np.array([.8, .2])[active]))
        state["history"].append({"epoch": epoch, "training_loss": loss,
            "validation_rmse": scores["rmse"], "validation_mae": scores["mae"],
            "training_seconds": training_seconds, "validation_seconds": validation_seconds,
            "dynamic_missing_pct": 100 * (1 - retained / n_available),
            "effective_missing_pct": 100 * (1 - retained / observed.numel())})
        state.update(best=best, finished=stop or epoch == spec["max_epochs"],
                     model=clone_weights(model), optimizer=optimizer.state_dict(),
                     stop_reason="patience" if stop else "max_epochs" if epoch == spec["max_epochs"] else None)
        save_checkpoint(path, state)
        if state["finished"]:
            break
    return state

