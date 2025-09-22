# coding:utf8
import os
import math
import tqdm
import numpy as np
import torch
import torch.utils.data as data
from models.lstm import LSTM
from models.attlstm import AttLSTM
from dataset import SemDataset
import dataset
from utils.metric_v2 import get_metrics
from utils.callbacks import Callback, CallbackList, ModelCheckpoint, EarlyStopping, TqdmProgressCallback


def validating(model, dataset, batch_size, num_workers):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    model.eval()
    dataloader = data.DataLoader(dataset,
                                batch_size=batch_size,
                                shuffle=False,
                                num_workers=num_workers,
                                pin_memory=True)

    predict_label_and_marked_label_list = []
    with torch.no_grad():
        for (inputs, labels) in tqdm.tqdm(dataloader):
            inputs, labels = inputs.cuda(), labels.cuda()
            scores = model(inputs)
            predicts = scores.argmax(dim=1).cpu().tolist()
            true_labels = labels.cpu().tolist()

            for pred, true in zip(predicts, true_labels):
                predict_label_and_marked_label_list.append(([pred], [true]))

    model.train()
    metrics = get_metrics(predict_label_and_marked_label_list)
    print(f"Confusion Matrix:\n{np.array(metrics['confusion_matrix'])}")
    
    return metrics['macro_f1'], metrics['accuracy'], metrics['weighted_f1'], metrics


def training(model,
        train_path,
        val_path,
        vocab,
        label_map,
        max_len,
        augment,
        batch_size,
        shuffle,
        num_workers,
        weight_decay,
        model_path = None,
        loss_fn=None,
        max_epoch=10,
        validate_every=1,
        lr=0.0001,
        lr2=None,
        callbacks=None
            ):
    
    """Train model with callbacks for monitoring and control."""
    # Initialize callbacks if not provided
    callbacks = CallbackList(callbacks or [])
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    if model_path:
        model.load(model_path)
    print(model)

    if not os.path.exists('checkpoints'):
        os.makedirs('checkpoints')
        print("Created checkpoints directory")

    dataset = SemDataset(txt_file=train_path,
                        vocab=vocab,
                        label_map=label_map,
                        max_len=max_len,
                        augment=augment,
                        train_mode=True)

    dataloader = data.DataLoader(dataset,
                                batch_size=batch_size,
                                shuffle=shuffle,
                                num_workers=num_workers,
                                pin_memory=True)

    loss_function = loss_fn if loss_fn is not None else torch.nn.CrossEntropyLoss()
    optimizer = model.get_optimizer(lr, lr2, weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
    best_score = 0.0
    best_path = None
    
    logs = {'model': model}
    callbacks.on_train_begin(logs)

    for epoch in range(max_epoch):
        total_loss = 0.0
        model.train()
        logs = {'model': model, 'epoch': epoch}
        callbacks.on_epoch_begin(epoch, logs)
        
        progress_bar = tqdm.tqdm(dataloader, desc=f"Epoch {epoch+1}/{max_epoch}")
        for batch_idx, (inputs, labels) in enumerate(progress_bar):
            batch_logs = {'batch': batch_idx, 'size': len(inputs)}
            callbacks.on_batch_begin(batch_idx, batch_logs)
            
            inputs, labels = inputs.cuda(), labels.cuda()
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
            batch_logs.update({'loss': loss.item()})
            callbacks.on_batch_end(batch_idx, batch_logs)
            progress_bar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = total_loss / len(dataloader)
        print(f"[Epoch {epoch+1}] Training Loss: {avg_loss:.4f}")

        if (epoch + 1) % validate_every == 0:
            val_dataset = SemDataset(txt_file=val_path,
                                    vocab=vocab,
                                    label_map=label_map,
                                    max_len=max_len,
                                    augment=False,
                                    train_mode=False)
            
            # Validation begins
            val_logs = {'model': model}
            callbacks.on_validation_begin(val_logs)
            
            f1, accuracy, weighted_f1, metrics_dict = validating(model, val_dataset, batch_size, num_workers)
            print(f"Validation -> F1: {f1:.4f}, Precision: {accuracy:.4f}, Recall: {weighted_f1:.4f}")
            
            # Update logs with validation metrics
            epoch_logs = {
                'model': model,
                'loss': avg_loss,
                'macro_f1': f1,
                'accuracy': accuracy,
                'weighted_f1': weighted_f1,
                'metrics': metrics_dict
            }
            
            # Manually handle model checkpointing (can be moved to a callback)
            if f1 > best_score:
                best_score = f1
                best_path = model.save(name=f"best_{f1:.4f}.pth")
                print(f"New best model saved to {best_path}")
                epoch_logs['model_path'] = best_path
                epoch_logs['model_state_dict'] = model.state_dict()
            else:
                if best_path:
                    model.load(best_path)
            
            scheduler.step(f1)
            
            callbacks.on_validation_end(epoch_logs)
        
        callbacks.on_epoch_end(epoch, epoch_logs)
        
        # Check for early stopping flag
        if epoch_logs.get('early_stopping', False):
            print("Early stopping triggered")
            break
    
    callbacks.on_train_end({'model': model, 'best_score': best_score, 'best_path': best_path})
    return model, best_path


if __name__ == '__main__':
    vocab_build = dataset.build_vocab(r'C:\\Users\\USER\\Documents\\FinalSubmission\\tweeteval\\basic_train_dataset.txt')
    model_lstm = LSTM(  kmax_pooling=3, 
                        linear_hidden_size=128,
                        hidden_size=256, 
                        num_layers=2, 
                        num_classes=3, 
                        embedding_path=r'C:\\Users\\USER\\Documents\\FinalSubmission\\glove.6B\\glove.6B.100d.txt',
                        embedding_dim=100, 
                        vocab=vocab_build, 
                        type_='attention',
                        pooling=None, 
                        use_attention=True,
                        bidirection=True,
                        dropout=0.5 )
    
    # model_lstm = AttLSTM(   kmax_pooling=5, 
    #                     linear_hidden_size=128,
    #                     hidden_size=256, 
    #                     num_layers=2, 
    #                     num_classes=3, 
    #                     embedding_path=r'C:\\Users\\USER\\Documents\\FinalSubmission\\glove.6B\\glove.6B.100d.txt',
    #                     embedding_dim=100, 
    #                     vocab=vocab_build, 
    #                     type_='default',
    #                     pooling='kmax', 
    #                     use_attention=False,
    #                     bidirection=True,
    #                     dropout=0.5,
    #                     num_heads=8
    #                     )
    
    # Define callbacks
    # callbacks = [
    #     EarlyStopping(monitor='macro_f1', patience=10, verbose=True),
    #     ModelCheckpoint(filepath='best_run/model_{epoch}_{macro_f1:.4f}.pth', 
    #                     monitor='macro_f1', verbose=True)
    # ]
    
    training(   model=model_lstm,
                train_path=r'C:\\Users\\USER\\Documents\\FinalSubmission\\tweeteval\\basic_train_dataset.txt',
                val_path=r'C:\\Users\\USER\\Documents\\FinalSubmission\\tweeteval\\basic_val_dataset.txt',
                vocab=vocab_build, 
                label_map=None,
                max_len=128, 
                augment=False, 
                batch_size=64, 
                shuffle=False, 
                num_workers=2, 
                weight_decay=1e-3, 
                max_epoch=25,
                lr=1e-4,
                lr2=2e-4  )