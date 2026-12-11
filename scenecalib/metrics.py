"""VOC-style detection metrics and the label-free FP32/INT8 agreement score used by the probe."""
from __future__ import annotations

import numpy as np

from .data import PERSON

IOU_THRS = np.round(np.arange(0.5, 0.96, 0.05), 2)
N_CLASSES = 20


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of ``[x1, y1, x2, y2]`` boxes in the VOC (+1 pixel) convention."""
    aw, ah = (a[:, 2] - a[:, 0]) + 1, (a[:, 3] - a[:, 1]) + 1
    bw, bh = (b[:, 2] - b[:, 0]) + 1, (b[:, 3] - b[:, 1]) + 1
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]) + 1, 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]) + 1, 0, None)
    inter = ix * iy
    return inter / (aw[:, None] * ah[:, None] + bw[None, :] * bh[None, :] - inter)


def average_precision(tp, fp, npos: int) -> float:
    """All-point interpolated average precision; NaN for a class without positives."""
    if npos == 0:
        return np.nan
    tpc, fpc = np.cumsum(tp), np.cumsum(fp)
    rec = tpc / npos
    prec = tpc / np.maximum(tpc + fpc, 1e-9)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[0], prec, [0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    i = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def evaluate(preds, anns, rec_thr: float = 0.3, small_rel: float = 0.01) -> dict:
    """VOC matching over a list of images; objects marked difficult are ignored.

    ``preds[k] = (boxes, scores, labels)`` and ``anns[k]`` (see ``VOC.annotation``) describe image ``k``.
    Returns mAP@0.5, mAP@[.5:.95], per-class AP@0.5 and operating-point recalls (score >= ``rec_thr``,
    IoU >= 0.5) for all objects, persons, small objects (area below ``small_rel`` of the image) and
    truncated objects.
    """
    S, L, G, V = [], [], [], []
    offset = 0
    gt_lab, gt_diff, gt_area, gt_trunc = [], [], [], []
    for (b, s, l), a in zip(preds, anns):
        ng = len(a["labels"])
        if len(s):
            if ng:
                iou = box_iou(b, a["boxes"])
                iou[l[:, None] != a["labels"][None, :]] = -1
                g = iou.argmax(1)
                v = iou[np.arange(len(g)), g]
            else:
                g = np.zeros(len(s), np.int64)
                v = np.full(len(s), -1.0)
            S.append(s)
            L.append(l)
            G.append(g + offset)
            V.append(v)
        gt_lab.append(a["labels"])
        gt_diff.append(a["difficult"])
        gt_trunc.append(a["truncated"])
        bb = a["boxes"]
        gt_area.append((bb[:, 2] - bb[:, 0]) * (bb[:, 3] - bb[:, 1]) / float(a["w"] * a["h"]))
        offset += ng
    gt_lab, gt_diff = np.concatenate(gt_lab), np.concatenate(gt_diff)
    gt_area, gt_trunc = np.concatenate(gt_area), np.concatenate(gt_trunc)
    if not S:
        S, L, G, V = [np.zeros(0)], [np.zeros(0, np.int64)], [np.zeros(0, np.int64)], [np.zeros(0)]
    S, L, G, V = (np.concatenate(x) for x in (S, L, G, V))
    G = np.minimum(G, max(len(gt_lab) - 1, 0))   # rows with V = -1 never match; keep their index valid
    order = np.argsort(-S, kind="stable")
    S, L, G, V = S[order], L[order], G[order], V[order]
    gdiff = gt_diff[G] if len(gt_lab) else np.zeros(len(G), bool)
    aps = np.zeros((len(IOU_THRS), N_CLASSES))
    tp50 = np.zeros(len(S), bool)
    for ti, thr in enumerate(IOU_THRS):
        hit = V >= thr
        ign = hit & gdiff
        cand = np.nonzero(hit & ~gdiff)[0]
        tp = np.zeros(len(S), bool)
        if len(cand):
            _, first = np.unique(G[cand], return_index=True)
            tp[cand[first]] = True
        fp = ~tp & ~ign
        if ti == 0:
            tp50 = tp
        for c in range(N_CLASSES):
            m = (L == c) & ~ign
            aps[ti, c] = average_precision(tp[m], fp[m], int(((gt_lab == c) & ~gt_diff).sum()))
    hit_gt = np.zeros(len(gt_lab), bool)
    hit_gt[G[tp50 & (S >= rec_thr)]] = True
    valid = ~gt_diff
    person, small, trunc = valid & (gt_lab == PERSON), valid & (gt_area < small_rel), valid & gt_trunc

    def frac(mask):
        return float(hit_gt[mask].mean()) if mask.any() else float("nan")

    return {"map50": float(np.nanmean(aps[0])), "map5095": float(np.nanmean(aps.mean(0))),
            "ap50_cls": aps[0].tolist(), "rec_all": frac(valid), "rec_person": frac(person),
            "rec_small": frac(small), "rec_trunc": frac(trunc), "n_gt": int(valid.sum()),
            "n_person": int(person.sum()), "n_small": int(small.sum()), "n_trunc": int(trunc.sum())}


def pseudo_map(pred_q, pred_ref, thr: float = 0.3) -> float:
    """mAP@0.5 of INT8 detections against FP32 detections with score >= ``thr`` as pseudo ground truth."""
    S, L, G, V = [], [], [], []
    offset, ref_labels = 0, []
    for (b, s, l), (rb, rs, rl) in zip(pred_q, pred_ref):
        keep = rs >= thr
        gb, gl = rb[keep], rl[keep]
        if len(s):
            if len(gl):
                iou = box_iou(b, gb)
                iou[l[:, None] != gl[None, :]] = -1
                g = iou.argmax(1)
                v = iou[np.arange(len(g)), g]
            else:
                g = np.zeros(len(s), np.int64)
                v = np.full(len(s), -1.0)
            S.append(s)
            L.append(l)
            G.append(g + offset)
            V.append(v)
        ref_labels.append(gl)
        offset += len(gl)
    ref_labels = np.concatenate(ref_labels)
    if not S:
        return 0.0
    S, L, G, V = (np.concatenate(x) for x in (S, L, G, V))
    order = np.argsort(-S, kind="stable")
    S, L, G, V = S[order], L[order], G[order], V[order]
    hit = np.nonzero(V >= 0.5)[0]
    tp = np.zeros(len(S), bool)
    if len(hit):
        _, first = np.unique(G[hit], return_index=True)
        tp[hit[first]] = True
    aps = [average_precision(tp[L == c], ~tp[L == c], int((ref_labels == c).sum())) for c in range(N_CLASSES)]
    return float(np.nanmean(aps))
