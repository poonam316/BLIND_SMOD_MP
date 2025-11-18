import torch
import torch.nn.functional as F

def seg2det_loss(pred, gt):
    pred = torch.sigmoid(pred)

    # IoU Loss
    inter = (pred * gt).sum()
    union = pred.sum() + gt.sum() - inter
    iou_loss = 1 - inter / (union + 1e-7)

    # RP loss
    rp_loss = 1 - inter / (pred.sum() + 1e-7)

    return iou_loss + rp_loss
