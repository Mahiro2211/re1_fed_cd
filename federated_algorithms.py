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
