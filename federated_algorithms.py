"""
Federated weight aggregation strategies.

All functions operate on lists of state_dicts and are model-agnostic.
"""

import copy
import torch


def average_weights(w):
    """FedAvg: simple uniform average of weights.

    Args:
        w: list of state_dicts

    Returns:
        averaged state_dict
    """
    with torch.no_grad():
        w_avg = copy.deepcopy(w[0])
        for key in w_avg.keys():
            if not w_avg[key].is_floating_point():
                # integer counters (e.g. BN num_batches_tracked) are not weights
                w_avg[key] = sum(w[i][key] for i in range(len(w)))
                continue
            for i in range(1, len(w)):
                w_avg[key] += w[i][key]
            w_avg[key] = torch.div(w_avg[key], len(w))
    return w_avg


def weighted_average_weights(w, client_dataset_len):
    """Weighted FedAvg: average weighted by client dataset size.

    Args:
        w: list of state_dicts
        client_dataset_len: list of int, dataset size per client

    Returns:
        weighted-averaged state_dict
    """
    with torch.no_grad():
        w_avg = copy.deepcopy(w[0])
        total = sum(client_dataset_len)
        for key in w_avg.keys():
            if not w_avg[key].is_floating_point():
                # integer counters (e.g. BN num_batches_tracked) are not weights
                w_avg[key] = sum(w[i][key] for i in range(len(w)))
                continue
            w_avg[key] = torch.mul(w_avg[key], float(client_dataset_len[0]))
            for i in range(1, len(w)):
                w_avg[key] += torch.mul(w[i][key], float(client_dataset_len[i]))
            w_avg[key] = torch.div(w_avg[key], float(total))
    return w_avg


# ──────────────────────── FedNova ────────────────────────


def fednova_aggregate(local_weights, local_steps, prev_global, client_dataset_len):
    """FedNova: objective-consistent aggregation (Wang et al., NeurIPS 2020).

    Server update per round:

        w_{t+1} = w_t + Σ_i coef_i * (w_i - w_t),
        coef_i = p_i * τ_i / Σ_j p_j * τ_j,    p_i = n_i / Σ_j n_j

    where τ_i is client i's number of local optimizer steps this round and w_i
    its locally trained state_dict. Using each client's *raw* delta is exactly
    the paper's aggregation: τ_i * a_i with a_i = (w_i - w_t)/τ_i telescopes to
    the raw delta, so no client-side normalized update is needed. When all
    clients take the same number of steps, coef_i = p_i and this reduces
    exactly to weighted FedAvg.

    Args:
        local_weights: list of state_dicts of *locally trained* models (w_i).
        local_steps: list of int, per-client local optimizer step count τ_i.
            With gradient accumulation:
            τ_i = local_epochs * (num_batches // accumulate_iter
                                  + (1 if num_batches % accumulate_iter else 0)).
        prev_global: state_dict broadcast to clients at round start (w_t).
        client_dataset_len: list of int, dataset size per client (n_i).

    Returns:
        Complete new global state_dict, directly loadable via load_state_dict.
    """
    with torch.no_grad():
        total = sum(client_dataset_len)
        p = [float(n) / float(total) for n in client_dataset_len]
        denom = sum(pi * ti for pi, ti in zip(p, local_steps))
        w_avg = copy.deepcopy(prev_global)
        for key in w_avg.keys():
            if not w_avg[key].is_floating_point():
                # integer counters (e.g. BN num_batches_tracked) are not weights;
                # same convention as weighted_average_weights
                w_avg[key] = sum(lw[key] for lw in local_weights)
                continue
            acc = torch.zeros_like(w_avg[key])
            for i, lw in enumerate(local_weights):
                acc += (p[i] * local_steps[i] / denom) * (lw[key] - prev_global[key])
            w_avg[key] += acc
    return w_avg
