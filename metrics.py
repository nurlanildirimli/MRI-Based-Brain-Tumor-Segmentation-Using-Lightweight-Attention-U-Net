import torch
import torch.nn as nn
import torch.nn.functional as F

def _flatten_binary_masks(pred: torch.Tensor, target: torch.Tensor):
    if pred.dim() == 4:
        pred = pred.squeeze(1)
    if target.dim() == 4:
        target = target.squeeze(1)

    pred = pred.view(pred.size(0), -1)
    target = target.view(target.size(0), -1)

    return pred, target

def _binarize_probs(pred: torch.Tensor, threshold: float = 0.5):
    return (pred >= threshold).float()

def dice_coefficient(
    logits: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-6,
    threshold: float = 0.5,
) -> torch.Tensor:
    
    probs = torch.sigmoid(logits)

    probs, target = _flatten_binary_masks(probs, target)

    intersection = (probs * target).sum(dim=1)
    union = probs.sum(dim=1) + target.sum(dim=1)

    dice = (2.0 * intersection + eps) / (union + eps)
    return dice.mean()

def iou_score(
    logits: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-6,
    threshold: float = 0.5,
) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    probs, target = _flatten_binary_masks(probs, target)

    preds_bin = _binarize_probs(probs, threshold)

    intersection = (preds_bin * target).sum(dim=1)
    union = preds_bin.sum(dim=1) + target.sum(dim=1) - intersection

    iou = (intersection + eps) / (union + eps)
    return iou.mean()

def sensitivity(
    logits: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-6,
    threshold: float = 0.5,
) -> torch.Tensor:

    probs = torch.sigmoid(logits)
    probs, target = _flatten_binary_masks(probs, target)

    preds_bin = _binarize_probs(probs, threshold)

    tp = (preds_bin * target).sum(dim=1)
    fn = ((1 - preds_bin) * target).sum(dim=1)

    sens = (tp + eps) / (tp + fn + eps)
    return sens.mean()

def specificity(
    logits: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-6,
    threshold: float = 0.5,
) -> torch.Tensor:

    probs = torch.sigmoid(logits)
    probs, target = _flatten_binary_masks(probs, target)

    preds_bin = _binarize_probs(probs, threshold)

    tn = ((1 - preds_bin) * (1 - target)).sum(dim=1)
    fp = (preds_bin * (1 - target)).sum(dim=1)

    spec = (tn + eps) / (tn + fp + eps)
    return spec.mean()

def boundary_f1(
    logits: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-6,
    threshold: float = 0.5,
) -> torch.Tensor:


    if logits.dim() != 4 or target.dim() != 4:
        raise ValueError("boundary_f1 için logits ve target (N,1,H,W) bekleniyor.")

    pred_bin = _binarize_probs(torch.sigmoid(logits), threshold)
    tgt_bin = target.float()

    kernel = torch.ones((1, 1, 3, 3), device=logits.device)

    def _edge_map(x):
        x_max = F.max_pool2d(x, kernel_size=3, stride=1, padding=1)
        edges = (x_max - x).abs()

        return (edges > 0).float()

    pred_edges = _edge_map(pred_bin)
    tgt_edges = _edge_map(tgt_bin)

    pred_edges_flat = pred_edges.view(pred_edges.size(0), -1)
    tgt_edges_flat = tgt_edges.view(tgt_edges.size(0), -1)

    tp = (pred_edges_flat * tgt_edges_flat).sum(dim=1)
    fp = (pred_edges_flat * (1 - tgt_edges_flat)).sum(dim=1)
    fn = ((1 - pred_edges_flat) * tgt_edges_flat).sum(dim=1)

    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    f1 = (2 * precision * recall + eps) / (precision + recall + eps)

    return f1.mean()

class DiceLoss(nn.Module):

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs, target = _flatten_binary_masks(probs, target)

        intersection = (probs * target).sum(dim=1)
        union = probs.sum(dim=1) + target.sum(dim=1)

        dice = (2.0 * intersection + self.eps) / (union + self.eps)
        loss = 1.0 - dice

        return loss.mean()

class BCEDiceLoss(nn.Module):

    def __init__(self, alpha: float = 0.5, beta: float = 0.5, eps: float = 1e-6):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss(eps=eps)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, target)
        dice_loss = self.dice(logits, target)
        return self.alpha * bce_loss + self.beta * dice_loss

if __name__ == "__main__":

    N, H, W = 2, 256, 256
    logits = torch.randn(N, 1, H, W)
    target = (torch.rand(N, 1, H, W) > 0.7).float()

    dice = dice_coefficient(logits, target)
    iou = iou_score(logits, target)
    sens = sensitivity(logits, target)
    spec = specificity(logits, target)

    loss_fn = BCEDiceLoss(alpha=0.5, beta=0.5)
    loss = loss_fn(logits, target)

    print("Dice:", dice.item())
    print("IoU:", iou.item())
    print("Sensitivity:", sens.item())
    print("Specificity:", spec.item())
    print("BCEDiceLoss:", loss.item())
