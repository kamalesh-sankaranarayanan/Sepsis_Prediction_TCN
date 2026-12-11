"""Grouped trajectory perturbations and temporal attention, never labelled SHAP."""
import json

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from .study import collate


@torch.inference_mode()
def local_effects(model, inputs, reference, output_hour=None):
    """Replace each feature's value/missing/delta history with a TRAIN donor.

    Effects are original score minus perturbed score for a specified output.
    No padded/future rows are sent to the model. Not a causal effect or SHAP.
    """
    x = torch.as_tensor(inputs, dtype=torch.float32)
    ref = torch.as_tensor(reference, dtype=torch.float32)
    t = len(x)-1 if output_hour is None else int(output_hour)
    if x.ndim != 2 or x.shape[1] not in (80, 120) or not 0 <= t < len(x):
        raise ValueError("Invalid explanation inputs/hour")
    if ref.ndim != 2 or ref.shape[0] <= t or ref.shape[1] < x.shape[1]:
        raise ValueError("Training reference must cover the complete explained prefix")
    x = x[:t+1]
    variants = x[None].repeat(41, 1, 1)
    for feature in range(40):
        channels = list(range(feature, x.shape[1], 40))
        variants[feature+1, :, channels] = ref[:t+1, channels]
    model.eval()
    scores = torch.sigmoid(model(variants))[:, -1].cpu().numpy()
    return {"score": float(scores[0]), "effects": (scores[0]-scores[1:]).tolist(),
            "output_row": t, "method": "grouped training-donor trajectory replacement",
            "interpretation": "positive effect means replacing this trajectory lowered the score; not causal or SHAP"}


@torch.inference_mode()
def permutation_importance(model, items, seed=2026, repeats=3):
    """AP drop after same-length patient permutations; group all feature channels."""
    x, y, mask = collate(items)
    lengths = mask.sum(1)
    model.eval()
    truth = y[mask].numpy()
    baseline = torch.sigmoid(model(x, lengths=lengths))[mask].numpy()
    if len(np.unique(truth)) < 2:
        raise ValueError("Importance sample must contain both classes")
    ap = average_precision_score(truth, baseline)
    rng = np.random.default_rng(seed)
    values = np.zeros((40, repeats))
    groups = [np.flatnonzero(lengths.numpy() == length) for length in np.unique(lengths.numpy())]
    movable = sum(len(group) for group in groups if len(group) > 1)
    for repeat in range(repeats):
        donor = np.arange(len(items))
        for group in groups:
            donor[group] = rng.permutation(group)
        for feature in range(40):
            changed = x.clone()
            channels = list(range(feature, x.shape[-1], 40))
            changed[:, :, channels] = x[donor][:, :, channels]
            score = torch.sigmoid(model(changed, lengths=lengths))[mask].numpy()
            values[feature, repeat] = ap-average_precision_score(truth, score)
    return {"baseline_ap": float(ap), "drop_mean": values.mean(1).tolist(),
            "drop_std": values.std(1, ddof=1).tolist(), "drops": values.tolist(),
            "patients": len(items), "movable_patients": movable,
            "hours": len(truth), "positive_hours": int(truth.sum()), "repeats": repeats,
            "seed": seed, "method": "same-length patient permutation of grouped clinical/missing/delta trajectories",
            "limitations": "descriptive sample; correlated features, donor realism and singleton length groups limit interpretation"}


@torch.inference_mode()
def attention_weights(model, inputs):
    x = torch.as_tensor(inputs, dtype=torch.float32)
    model.eval()
    _, weights = model(x[None], return_attention=True)
    return weights[0].cpu().numpy()


def export_explanations(model, attention_model, train, test, out, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(exist_ok=False)
    rng = np.random.default_rng(2026)
    indices = np.sort(rng.choice(len(test), min(256, len(test)), replace=False))
    global_result = permutation_importance(model, [test[int(i)] for i in indices])
    global_result["patient_ids"] = [test.ids[int(i)] for i in indices]
    global_result["feature_names"] = names
    (out/"global_importance.json").write_text(json.dumps(global_result, indent=2), encoding="utf-8")
    order = np.argsort(global_result["drop_mean"])[-15:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(np.array(names)[order], np.array(global_result["drop_mean"])[order],
            xerr=np.array(global_result["drop_std"])[order], color="#0f766e")
    ax.set(xlabel="Average precision drop (3 permutations; descriptive SD)", title="Grouped feature importance on 256 held-out patients")
    fig.tight_layout(); fig.savefig(out/"global_importance.png", dpi=160); plt.close(fig)
    # A fixed real training donor, not a test-derived background.
    donor_index = next(i for i, (x, _) in enumerate(train.items) if len(x) == 72)
    reference = train[donor_index][0].numpy()
    np.savez_compressed(out/"training_reference.npz", inputs=reference, patient_id=train.ids[donor_index])
    selected = []
    for positive in (True, False):
        selected.extend([i for i, (_, y) in enumerate(test.items) if bool(y.any()) == positive][:2])
    patients = []
    for i in selected:
        x, y = test[i]
        positives = np.flatnonzero(y.numpy())
        hour = int(positives[0]) if len(positives) else len(y)-1
        local = local_effects(model, x.numpy(), reference, hour)
        local.update(patient_id=test.ids[i], supplied_label=float(y[hour]), donor_id=train.ids[donor_index])
        patients.append(local)
        order = np.argsort(np.abs(local["effects"]))[-12:]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(np.array(names)[order], np.array(local["effects"])[order], color="#0f766e")
        ax.set(xlabel="Original score minus training-donor replacement score", title=f"{test.ids[i]}: output row {hour+1} (not SHAP)")
        fig.tight_layout(); fig.savefig(out/f"{test.ids[i]}_features.png", dpi=160); plt.close(fig)
        weights = attention_weights(attention_model, x[:hour+1])
        np.savez_compressed(out/f"{test.ids[i]}_attention.npz", weights=weights)
        fig, ax = plt.subplots(figsize=(6, 5))
        plot = ax.imshow(weights, origin="lower", cmap="viridis", aspect="auto")
        ax.set(xlabel="Key row (earlier/current)", ylabel="Query row", title=f"E2 temporal attention: {test.ids[i]}")
        fig.colorbar(plot, ax=ax); fig.tight_layout(); fig.savefig(out/f"{test.ids[i]}_attention.png", dpi=160); plt.close(fig)
    (out/"patient_explanations.json").write_text(json.dumps(patients, indent=2), encoding="utf-8")
    return {"global": global_result, "examples": patients, "attention_source": "E2; separate from selected E1 model",
            "warning": "Temporal hidden-state allocation is not clinical feature importance or causal explanation"}
