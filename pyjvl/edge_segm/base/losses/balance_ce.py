import torch


def balance_ce_mask(targets, ignore_cls=0):
    ignore_mask = targets == ignore_cls
    bc = torch.bincount(targets.long().ravel())
    cls_mask = torch.ones_like(bc)
    if ignore_cls != -1:
        cls_mask[ignore_cls] = 0
        bc[ignore_cls] = 1

    total = torch.count_nonzero(~ignore_mask)

    weight = cls_mask * total / len(bc) * bc
    return weight, total
