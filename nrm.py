import numpy as np
from scipy import ndimage

def mask_to_boxes(mask):
    lbl, n = ndimage.label(mask)
    boxes = []
    for i in range(1, n+1):
        ys, xs = np.where(lbl == i)
        if len(xs)==0: continue
        boxes.append([xs.min(), ys.min(), xs.max(), ys.max()])
    return boxes

def nrm_merge(boxes):
    if len(boxes) <= 1: return boxes

    merged = []
    boxes = sorted(boxes)

    cur = boxes[0]
    for b in boxes[1:]:
        if b[0] - cur[2] < 20:  # distance threshold
            cur = [cur[0], cur[1], max(cur[2], b[2]), max(cur[3], b[3])]
        else:
            merged.append(cur)
            cur = b
    merged.append(cur)

    return merged
