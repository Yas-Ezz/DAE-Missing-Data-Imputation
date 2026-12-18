"""Deterministic CPU training and epoch-boundary resume for denoising models."""
import random
from time import perf_counter

import numpy as np
import torch

from .evaluation import reconstruction_errors
from .models import DenoisingAutoencoder
from .experiments.exp01_classical_baselines import atomic_save


def seed_training(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def model_input(values, observed, mask_aware):
    zero_filled = torch.where(observed, values, 0.0)
    return torch.cat((zero_filled, observed.to(values.dtype)), dim=1) if mask_aware else zero_filled


def corrupt(available, rate, generator):
    return available & (torch.rand(available.shape, generator=generator) >= rate)


def eligible_mse(prediction, targets, available):
    eligible_prediction, eligible_target = prediction[available], targets[available]
    if not eligible_target.numel():
        raise ValueError("A training batch has no available targets")
    return torch.nn.functional.mse_loss(eligible_prediction, eligible_target)


def clone_weights(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def update_best(model, best, epoch, rmse, patience):
    if best is None or rmse < best["rmse"]:
        best = {"epoch": epoch, "rmse": rmse, "weights": clone_weights(model)}
    return best, epoch - best["epoch"] >= patience


def save_checkpoint(path, payload):
    atomic_save(path, lambda handle: torch.save(payload, handle), binary=True)


def restore_model(path, architecture):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["architecture"] != architecture:
        raise ValueError("Checkpoint architecture mismatch")
    model = DenoisingAutoencoder(architecture)
    model.load_state_dict(state["best"]["weights"])
    model.eval()
    return model, state


@torch.inference_mode()
def predict(model, values, mask, batch_size):
    model.eval()
    values = torch.as_tensor(values, dtype=torch.float32)
    observed = torch.as_tensor(mask, dtype=torch.bool)
    parts = [model(model_input(x, m, model.mask_aware))
             for x, m in zip(values.split(batch_size), observed.split(batch_size))]
    prediction = torch.cat(parts).numpy().astype(np.float64)
    if prediction.shape != tuple(values.shape) or not np.isfinite(prediction).all():
        raise ValueError("Nonfinite prediction or unexpected output shape")
    return prediction


def train_fit(architecture, seed, train, available, validation, validation_mask, settings, path, identity):
    seed_training(seed)
    model = DenoisingAutoencoder(architecture)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"],
                                 weight_decay=settings["weight_decay"])
    state = {"architecture": architecture, "identity": identity, "history": [], "best": None,
             "finished": False}
    if path.is_file():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["identity"] != identity or state["architecture"] != architecture:
            raise ValueError(f"Checkpoint identity mismatch at {path}")
        if state["finished"]:
            return state
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
    available = torch.as_tensor(available, dtype=torch.bool)
    targets = torch.as_tensor(np.where(available.numpy(), train, np.nan), dtype=torch.float32)
    if not torch.isfinite(targets[available]).all():
        raise ValueError("Available training targets must be finite")
    rate = settings["dynamic_rate"]
    for epoch in range(len(state["history"]) + 1, settings["max_epochs"] + 1):
        generator = torch.Generator().manual_seed(seed * 100003 + epoch)
        started = perf_counter()
        model.train()
        squared_sum, seen, retained = 0.0, 0, 0
        for rows in torch.randperm(len(targets), generator=generator).split(settings["batch_size"]):
            eligible = available[rows]
            if not eligible.any():
                continue
            values = targets[rows]
            observed = corrupt(eligible, rate, generator)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(model_input(values, observed, model.mask_aware))
            loss = eligible_mse(prediction, values, eligible)
            if not loss.isfinite():
                raise ValueError(f"Nonfinite loss at epoch {epoch}")
            loss.backward()
            if not all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()):
                raise ValueError(f"Missing or nonfinite gradients at epoch {epoch}")
            optimizer.step()
            count = int(eligible.sum())
            squared_sum += loss.item() * count
            seen += count
            retained += int(observed.sum())
        train_seconds = perf_counter() - started
        if not seen:
            raise ValueError("No eligible training targets")
        started = perf_counter()
        predictions = predict(model, validation, validation_mask, settings["batch_size"])
        val = reconstruction_errors(validation, predictions, validation_mask)
        validation_seconds = perf_counter() - started
        best, stop = update_best(model, state["best"], epoch, val["rmse"], settings["patience"])
        state["history"].append({
            "epoch": epoch, "train_mse": squared_sum / seen,
            "validation_rmse": val["rmse"], "validation_mae": val["mae"],
            "train_seconds": train_seconds, "validation_seconds": validation_seconds,
            "original_missing_rate": 1 - seen / targets.numel(), "eligible_targets": seen,
            "dynamic_rate": 1 - retained / seen, "combined_missing_rate": 1 - retained / targets.numel(),
        })
        state.update(best=best, finished=stop or epoch == settings["max_epochs"],
                     stop_reason="patience" if stop else "max_epochs" if epoch == settings["max_epochs"] else None,
                     model=clone_weights(model), optimizer=optimizer.state_dict())
        save_checkpoint(path, state)
        if state["finished"]:
            break
    return state

