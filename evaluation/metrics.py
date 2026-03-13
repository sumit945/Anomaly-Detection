import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

def compute_classification_metrics(preds, targets, num_classes):
    """
    Computes Accuracy, Precision, Recall, F1-Score (Macro), AUC-ROC
    """
    preds_cls = torch.argmax(preds, dim=1).cpu().numpy()
    targets_np = targets.cpu().numpy()
    
    acc = accuracy_score(targets_np, preds_cls)
    precision, recall, f1, _ = precision_recall_fscore_support(targets_np, preds_cls, average='macro', zero_division=0)
    
    # AUC-ROC requires probabilities
    probs = torch.softmax(preds, dim=1).cpu().numpy()
    try:
        if num_classes > 2:
            auc = roc_auc_score(targets_np, probs, multi_class='ovr')
        else:
            auc = roc_auc_score(targets_np, probs[:, 1])
    except ValueError:
        auc = 0.5 # Handle cases where a batch might only have 1 class
        
    return {
        "Accuracy (%)": acc * 100,
        "Precision": precision * 100,
        "Recall": recall * 100,
        "F1-Score": f1 * 100,
        "AUC-ROC": auc
    }

def compute_distance_metrics(preds, targets, epsilon=1e-8):
    """
    Computes RMSE and NMAE for distance estimation
    """
    preds_np = preds.cpu().numpy()
    targets_np = targets.cpu().numpy()
    
    rmse = np.sqrt(np.mean((preds_np - targets_np)**2))
    nmae = np.mean(np.abs(preds_np - targets_np) / (targets_np + epsilon))
    
    return {
        "RMSE (m)": rmse,
        "NMAE": nmae
    }

def expected_calibration_error(preds, targets, n_bins=10):
    """
    Computes Expected Calibration Error (ECE)
    """
    probs = torch.softmax(preds, dim=1)
    confidences, predictions = torch.max(probs, dim=1)
    
    confidences = confidences.cpu().numpy()
    predictions = predictions.cpu().numpy()
    targets = targets.cpu().numpy()
    
    accuracies = (predictions == targets)
    
    ece = np.zeros(1)
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    
    for bin_lower, bin_upper in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            
    return {"ECE": ece.item()}
