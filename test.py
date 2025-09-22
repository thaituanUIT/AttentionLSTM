# coding:utf-8
import torch
from torch.utils.data import DataLoader
from dataset import SemDataset
from models.lstm import LSTM
from models.attlstm import AttLSTM
from utils.metric_v2 import get_metrics
import tqdm
import csv
import dataset
import os 
def load_model(model_class, model_path, **model_kwargs):
    model = model_class(**model_kwargs)
    model.load(model_path)
    model.eval()
    return model.cuda()

def write_prediction_csv(preds, output_path):
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        
    with open(output_path, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'prediction'])
        for i, pred in enumerate(preds):
            writer.writerow([i, pred])

def test(model, test_path, vocab, max_len, batch_size, num_workers, output_path):
    dataset = SemDataset(
        txt_file=test_path,
        vocab=vocab,
        label_map=None,
        max_len=max_len,
        augment=False,
        train_mode=False,
        mapping=False)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in tqdm.tqdm(dataloader):
            inputs = inputs.cuda()
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    if all_labels and all_labels[0] is not None:
        # Correctly format data for get_metrics
        predict_label_and_marked_label_list = []
        for pred, true in zip(all_preds, all_labels):
            predict_label_and_marked_label_list.append(([pred], [true]))
        
        # Get metrics dictionary
        metrics = get_metrics(predict_label_and_marked_label_list)
        
        # Print comprehensive metrics
        print("\n===== Test Set Performance =====")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Macro F1: {metrics['macro_f1']:.4f}")
        print(f"Macro Precision: {metrics['macro_precision']:.4f}")
        print(f"Macro Recall: {metrics['macro_recall']:.4f}")
        print(f"Weighted F1: {metrics['weighted_f1']:.4f}")
        
        # Print per-class metrics
        print("\nPer-class metrics:")
        for i in range(len(metrics['class_precision'])):
            print(f"Class {i}: Precision={metrics['class_precision'][i]:.4f}, "
                f"Recall={metrics['class_recall'][i]:.4f}, "
                f"F1={metrics['class_f1'][i]:.4f}, "
                f"Support={metrics['class_support'][i]}")
        
        print("\nConfusion Matrix:")
        print(metrics['confusion_matrix'])

    write_prediction_csv(all_preds, output_path)
    print(f"Predictions written to: {output_path}")

if __name__ == '__main__':
    vocab = dataset.load_vocab("C:\\Users\\USER\\Documents\\FinalSubmission\\vocab\\basic_vocab.txt")
    
    model = load_model(
        model_class=LSTM,
        model_path='C:\\Users\\USER\\Documents\\FinalSubmission\\best_run\\LSTM_attention_basic.pth',
        kmax_pooling=3,
        hidden_size=256,
        num_classes=3,
        num_layers=2,
        linear_hidden_size=128,
        embedding_path='C:\\Users\\USER\\Documents\\FinalSubmission\\glove.6B\\glove.6B.100d.txt',
        embedding_dim=100,
        vocab=vocab,
        type_ = 'attention',
        pooling=None,
        use_attention = True,
        bidirection = True
    )
    
    # model = load_model(
    #     model_class=AttLSTM,
    #     model_path='C:\\Users\\USER\\Documents\\FinalSubmission\\best_run\\LSTM_kmax_raw.pth',
    #     kmax_pooling=5,
    #     hidden_size=256,
    #     num_classes=3,
    #     num_layers=2,
    #     linear_hidden_size=128,
    #     embedding_path='C:\\Users\\USER\\Documents\\FinalSubmission\\glove.6B\\glove.6B.100d.txt',
    #     embedding_dim=100,
    #     vocab=vocab,
    #     type_ = 'kmax',
    #     pooling='kmax',
    #     use_attention = False,
    #     bidirection = True,
    #     dropout=0.5,
    #     num_heads = 8
    # )

    test(
        model=model,
        test_path='C:\\Users\\USER\\Documents\\FinalSubmission\\tweeteval\\basic_test_dataset.txt',
        vocab=vocab,
        max_len=128,
        batch_size=64,
        num_workers=2,
        output_path='predictions/predictions_attention_basic.csv',
    )
