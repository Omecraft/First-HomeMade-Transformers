import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import TitanicSequenceDataset
from models import TitanicTransformer
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def train_and_visualize():
    # 1. Setup Data
    base_dir = os.path.dirname(os.path.abspath(__file__))
    # Assuming standard structure: root/data/train.csv
    data_path = os.path.join(base_dir, '..', 'data', 'train.csv')
    
    # Fallback to local if needed
    if not os.path.exists(data_path):
        data_path = os.path.join(base_dir, 'train.csv')

    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path} or local")
        return

    print("Loading Dataset...")
    train_dataset = TitanicSequenceDataset(data_path)
    # Batch size 32
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    print(f"Vocab Size: {train_dataset.get_vocab_size()}")
    
    # 2. Setup Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = TitanicTransformer(
        src_vocab_size=train_dataset.get_vocab_size() + 1,
        embed_size=32,
        num_layers=2,
        heads=4, 
        forward_expansion=2,
        dropout=0.1,
        max_length=7 
    ).to(device)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    # 3. Training Loop
    epochs = 50
    print("Starting Training...")
    
    loss_history = []
    acc_history = []
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data = data.to(device)
            target = target.to(device).unsqueeze(1) # (N, 1)
            
            # Forward
            scores = model(data)
            loss = criterion(scores, target)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # Accuracy
            preds = torch.sigmoid(scores) > 0.5
            correct += (preds == target).sum().item()
            total += target.size(0)
            
        epoch_loss = total_loss/len(train_loader)
        epoch_acc = correct / total
        
        loss_history.append(epoch_loss)
        acc_history.append(epoch_acc)
        
        if (epoch+1) % 5 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1}/{epochs}] Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

    # 4. Visualization -> Learning Curves
    print("\nGenerating Learning Curves...")
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(loss_history, label='Train Loss', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(acc_history, label='Train Accuracy', color='blue')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training Accuracy')
    plt.legend()
    
    plot_path = os.path.join(base_dir, 'training_curves.png')
    plt.savefig(plot_path)
    print(f"Saved training curves to {plot_path}")
    plt.close()

    # 5. Visualization -> Attention Map (The Cool Stuff)
    print("\nGenerating Attention Heatmap...")
    model.eval()
    
    # Grab one real sample
    example_data, example_target = train_dataset[0] # Tuple (Tensor, Tensor)
    # Add batch dim
    example_data = example_data.unsqueeze(0).to(device) # (1, 7)
    
    with torch.no_grad():
        logits, attention_list = model(example_data, return_attention=True)
    
    # attention_list is [Layer1_Att, Layer2_Att]
    # Each Att is (Batch=1, Heads=4, Seq=7, Seq=7)
    
    # We want Average Attention across all heads for Layer 0
    layer_idx = 0
    # Shape: (1, 4, 7, 7) -> Mean over heads (dim 1) -> (1, 7, 7) -> Squeeze -> (7, 7)
    att_matrix = attention_list[layer_idx].mean(dim=1).squeeze(0).cpu().numpy()
    
    # Feature names for labels
    feature_names = train_dataset.features # ['Pclass', 'Sex', ...]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(att_matrix, xticklabels=feature_names, yticklabels=feature_names, cmap='viridis', annot=True, fmt=".2f")
    plt.title(f"AVERAGE Attention Map (Layer {layer_idx}, All Heads combined)\n'Global Focus'")
    plt.xlabel("Key (Source Info)")
    plt.ylabel("Query (Target Word)")
    
    heatmap_path = os.path.join(base_dir, 'attention_heatmap_avg.png')
    plt.savefig(heatmap_path)
    print(f"Saved average attention heatmap to {heatmap_path}")
    plt.close()

if __name__ == "__main__":
    train_and_visualize()
