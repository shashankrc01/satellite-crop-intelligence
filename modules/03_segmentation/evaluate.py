import numpy as np

def iou_score(pred: np.ndarray, target: np.ndarray, num_classes: int = 9) -> dict:
    """
    Intersection over Union per class.
    IoU = TP / (TP + FP + FN)
    """
    scores = {}
    for cls in range(num_classes):
        pred_cls   = (pred == cls)
        target_cls = (target == cls)
        intersection = (pred_cls & target_cls).sum()
        union        = (pred_cls | target_cls).sum()
        if union == 0:
            scores[cls] = float('nan')  # class not present
        else:
            scores[cls] = intersection / union
    return scores

def dice_score(pred: np.ndarray, target: np.ndarray, num_classes: int = 9) -> dict:
    """
    Dice coefficient per class.
    Dice = 2*TP / (2*TP + FP + FN)
    More sensitive to small regions than IoU.
    """
    scores = {}
    for cls in range(num_classes):
        pred_cls   = (pred == cls)
        target_cls = (target == cls)
        tp = (pred_cls & target_cls).sum()
        fp = (pred_cls & ~target_cls).sum()
        fn = (~pred_cls & target_cls).sum()
        denom = 2*tp + fp + fn
        if denom == 0:
            scores[cls] = float('nan')
        else:
            scores[cls] = (2 * tp) / denom
    return scores

def mean_iou(pred: np.ndarray, target: np.ndarray, num_classes: int = 9) -> float:
    scores = iou_score(pred, target, num_classes)
    valid  = [v for v in scores.values() if not np.isnan(v)]
    return np.mean(valid)

def print_scores(iou: dict, dice: dict, class_names: list):
    print(f"\n{'Class':<25} {'IoU':>8} {'Dice':>8}")
    print("-" * 43)
    for cls, name in enumerate(class_names):
        i = iou.get(cls, float('nan'))
        d = dice.get(cls, float('nan'))
        i_str = f"{i:.3f}" if not np.isnan(i) else "  N/A"
        d_str = f"{d:.3f}" if not np.isnan(d) else "  N/A"
        print(f"{name:<25} {i_str:>8} {d_str:>8}")
    valid_ious = [v for v in iou.values() if not np.isnan(v)]
    print("-" * 43)
    print(f"{'Mean IoU':<25} {np.mean(valid_ious):>8.3f}")