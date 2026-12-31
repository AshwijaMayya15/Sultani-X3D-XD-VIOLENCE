import torch


def mil_loss(y_pred, batch_size=30, lam_smooth=8e-5, lam_sparse=8e-5):
    """y_pred: [2*batch_size*32, 1]; first `batch_size` bags anomalous, rest normal."""
    y = y_pred.view(-1, 32)
    anom, norm = y[:batch_size], y[batch_size:]
    hinge = torch.relu(1.0 - anom.max(1).values + norm.max(1).values).sum()
    smooth = ((anom[:, 1:] - anom[:, :-1]) ** 2).sum()
    sparse = anom.sum()
    return (hinge + lam_smooth * smooth + lam_sparse * sparse) / batch_size