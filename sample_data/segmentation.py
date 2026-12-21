"""Invented sample: scoring a segmentation."""


def dice_score(prediction, truth):
    """Overlap between the predicted mask and the ground truth mask, from 0 to 1."""
    overlap = sum(p and t for p, t in zip(prediction, truth))
    return 2 * overlap / (sum(prediction) + sum(truth))


def threshold_mask(probabilities, cutoff=0.5):
    """Turn network probabilities into a binary mask."""
    return [p >= cutoff for p in probabilities]
