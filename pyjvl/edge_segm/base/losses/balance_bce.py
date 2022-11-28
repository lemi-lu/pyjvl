import torch


@torch.no_grad()
def balance_bce_mask(targets, ignore_cls=2):
    mask = targets.clone().float()
    num_positive = torch.sum((mask == 1).float()).float()
    num_negative = torch.sum((mask == 0).float()).float()

    mask[mask == 1] = 1.0 * num_negative / (num_positive + num_negative)
    mask[mask == 0] = 1.0 * num_positive / (num_positive + num_negative)
    mask[mask == ignore_cls] = 0
    return mask, num_negative + num_positive
