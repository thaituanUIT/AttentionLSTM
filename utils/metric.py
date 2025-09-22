import math

def get_score(predict_label_and_marked_label_list, k=5):
    """_summary_

    Args:
        predict_label_and_marked_label_list (_type_): _description_
        k (int, optional): _description_. Defaults to 5.

    Returns:
        _type_: _description_
    """
    right_label_num = 0  
    right_label_at_pos_num = [0] * k
    total_samples = 0
    total_true_labels = 0

    for pred_labels, true_labels in predict_label_and_marked_label_list:
        total_samples += 1
        true_set = set(true_labels)
        total_true_labels += len(true_set)
        
        for pos in range(min(k, len(pred_labels))):
            if pred_labels[pos] in true_set:
                right_label_num += 1
                right_label_at_pos_num[pos] += 1

    # Weighted precision@k
    precision = sum(
        (right / total_samples) / math.log(2.0 + i) 
        for i, right in enumerate(right_label_at_pos_num)
    )

    recall = right_label_num / (total_true_labels + 1e-10)

    f1 = (2 * precision * recall) / (precision + recall + 1e-10)

    return f1, precision, recall, right_label_at_pos_num
