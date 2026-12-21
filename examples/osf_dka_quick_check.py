"""Minutes-long checks of a glucose task and model, before hours of training.

Used by ``osf_dka_prediction.py --quick-check``. Three questions:

1. **Do the inputs look right, and do they differ by label?** Simple glucose
   measures per patient, compared between patients with and without DKA.
2. **Can the model memorize?** It is trained on a few hundred segments, with
   dropout off. Failing at this means a bug or unsuitable training settings.
3. **Can it learn a pattern that is known to be there?** The label is replaced
   by "mean glucose is above the median", and the model is tested on other
   patients. Failing means the glucose signal doesn't reach the output.

If 2 and 3 pass and real training stays near chance, the inputs say little
about the label. Prints averages over patients and metrics only.
"""

import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from pyhealth.datasets import get_dataloader

MEASURES = ("mean glucose", "SD", "SD / mean (%)", "% time > 180", "% time > 250",
            "% time < 70", "% hours measured")


def glucose_measures(dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per segment: the measures (from measured hours only), label and patient."""
    # Undo the standardization: see where it sends 0 and 100 mg/dL.
    probe, _ = dataset.input_processors["glucose"].process(
        {"time": [0, 1], "values": [[0.0], [100.0]]})
    low, high = probe[0, 0].item(), probe[1, 0].item()
    rows, labels, patients = [], [], []
    for sample in dataset:
        value = sample["glucose"][0].double().numpy()
        measured = value[:, 1] < 0.5
        x = (value[measured, 0] - low) / (high - low) * 100
        mean, sd = x.mean(), x.std()
        rows.append([mean, sd, 100 * sd / mean, 100 * (x > 180).mean(), 100 * (x > 250).mean(),
                     100 * (x < 70).mean(), 100 * measured.mean()])
        labels.append(int(sample["label"].item()))
        patients.append(sample["patient_id"])
    return np.array(rows), np.array(labels), np.array(patients)


def compare_measures(rows, labels, patients) -> None:
    """Average of each measure per patient, by label, and how well it separates."""
    ids, where = np.unique(patients, return_inverse=True)
    counts = np.bincount(where)
    means = np.stack([np.bincount(where, weights=c) / counts for c in rows.T], axis=1)
    label = np.zeros(len(ids), dtype=int)
    label[where] = labels
    if min(label.sum(), len(label) - label.sum()) < 11:
        print("  too few patients per group to print averages")
        return
    print("1. Glucose measures, averaged over training patients:")
    print(f"  {'':<18}{'DKA':>9}{'no DKA':>9}{'ROC-AUC':>9}")
    for i, name in enumerate(MEASURES):
        print(f"  {name:<18}{means[label == 1, i].mean():>9.1f}{means[label == 0, i].mean():>9.1f}"
              f"{roc_auc_score(label, means[:, i]):>9.3f}")
    print("  (ROC-AUC of that measure alone, per patient; 0.5 = no difference, "
          "below 0.5 = lower with DKA)")


def fit_steps(model, samples, collate, device, steps, batch_size, lr, rng, dropout):
    """Trains for a number of steps; returns the mean loss of the last tenth."""
    model.to(device)
    model.train(dropout)
    if not dropout:  # recurrent layers on CUDA can't be trained in eval mode
        for module in model.modules():
            if isinstance(module, torch.nn.RNNBase):
                module.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses, order = [], []
    for _ in range(steps):
        if len(order) < batch_size:
            order = list(rng.permutation(len(samples)))
        batch = collate([samples[order.pop()] for _ in range(min(batch_size, len(samples)))])
        optimizer.zero_grad()
        loss = model(**batch)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses[-max(steps // 10, 1):]))


def auc(model, samples, collate, batch_size=128) -> float:
    model.eval()
    scores, truth = [], []
    with torch.no_grad():
        for i in range(0, len(samples), batch_size):
            out = model(**collate(samples[i:i + batch_size]))
            scores.append(out["y_prob"].float().cpu().reshape(-1))
            truth.append(out["y_true"].float().cpu().reshape(-1))
    return roc_auc_score(torch.cat(truth), torch.cat(scores))


def pick(rng, groups, n) -> list:
    """Up to ``n`` indices, the same number from each group, in random order."""
    size = min([n // len(groups)] + [len(g) for g in groups])
    return list(rng.permutation(np.concatenate(
        [rng.choice(g, size, replace=False) for g in groups])))


def quick_check(name, build, train, val, device, lr=1e-3, steps=300, batch_size=64, seed=0):
    """Runs the three checks.

    Args:
        name: Model name to print.
        build: Function returning a new, untrained model.
        train: Training split of a glucose segment task (dense view).
        val: Validation split.
        device: Torch device.
        lr: Learning rate of both trainings.
        steps: Training steps of each test.
        batch_size: Segments per step.
        seed: Seed of the sampling and the models.

    Returns:
        The two ROC-AUCs, ``{"memorize": ..., "planted": ...}``.
    """
    rng = np.random.default_rng(seed)
    collate = get_dataloader(train, batch_size=2).collate_fn
    rows, labels, patients = glucose_measures(train)
    compare_measures(rows, labels, patients)

    print(f"2. Memorizing 256 training segments ({name}, {steps} steps, dropout off):")
    start = time.monotonic()
    chosen = pick(rng, [np.flatnonzero(labels == k) for k in (0, 1)], 256)
    samples = [train[int(i)] for i in chosen]
    torch.manual_seed(seed)
    model = build()
    loss = fit_steps(model, samples, collate, device, steps, batch_size, lr, rng, dropout=False)
    memorize = auc(model, samples, collate)
    print(f"  training loss {loss:.3f}, ROC-AUC on the same segments {memorize:.3f} "
          f"({time.monotonic() - start:.0f}s)")

    print(f"3. Learning a planted label, 'mean glucose above the median' ({name}):")
    start = time.monotonic()
    level = rows[:, 0]
    cut = float(np.median(level))

    def planted(dataset, values, n):
        found = pick(rng, [np.flatnonzero(values <= cut), np.flatnonzero(values > cut)], n)
        return [{**(s := dataset[int(i)]), "label": torch.full_like(s["label"], values[i] > cut)}
                for i in found]

    samples = planted(train, level, 2048)
    held_out = planted(val, glucose_measures(val)[0][:, 0], 512)
    torch.manual_seed(seed)
    model = build()
    fit_steps(model, samples, collate, device, steps, batch_size, lr, rng, dropout=True)
    known = auc(model, held_out, collate)
    print(f"  ROC-AUC on other patients {known:.3f} ({time.monotonic() - start:.0f}s)")

    if known < 0.9:
        verdict = ("PROBLEM: the model misses a pattern that is in its input. "
                   "Fix this before trusting any real result.")
    elif memorize < 0.7:  # the multimodal model gets 0.78 on invented data with random labels
        verdict = ("The glucose signal gets through, but the model barely memorizes; "
                   "try a higher learning rate or more capacity.")
    else:
        verdict = ("The model and its inputs work. If real scores stay near 0.5, "
                   "these inputs say little about the label.")
    print(f"  => {verdict}")
    return {"memorize": memorize, "planted": known}
