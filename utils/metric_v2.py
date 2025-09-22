from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

def get_metrics(predict_label_and_marked_label_list):
    """
    Calculate metrics for sentiment analysis classification
    
    Args:
        predict_label_and_marked_label_list: List of (predicted_label, true_label) pairs
        
    Returns:
        Dictionary of metrics including accuracy, precision, recall, f1, and confusion matrix
    """
    y_true = []
    y_pred = []
    
    for pred_labels, true_labels in predict_label_and_marked_label_list:
        # For classification, we take the top prediction only
        y_pred.append(pred_labels[0])
        # Assuming true_labels is a list with a single element for classification
        y_true.append(true_labels[0])
    
    # Calculate accuracy
    accuracy = accuracy_score(y_true, y_pred)
    
    # Calculate precision, recall, f1 for each class
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None
    )
    
    # Calculate macro-averaged metrics (treats all classes equally)
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro'
    )
    
    # Calculate weighted-averaged metrics (accounts for class imbalance)
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted'
    )
    
    # Generate confusion matrix
    conf_matrix = confusion_matrix(y_true, y_pred)
    
    return {
        'accuracy': accuracy,
        'class_precision': precision.tolist(),
        'class_recall': recall.tolist(),
        'class_f1': f1.tolist(),
        'class_support': support.tolist(),
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'weighted_precision': weighted_precision,
        'weighted_recall': weighted_recall, 
        'weighted_f1': weighted_f1,
        'confusion_matrix': conf_matrix.tolist()
    }