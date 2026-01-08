import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import os

class TitanicSequenceDataset(Dataset):
    def __init__(self, csv_file, vocab=None):
        self.data = pd.read_csv(csv_file)
        self.vocab = vocab if vocab else {}
        self.is_train = vocab is None # If no vocab provided, we are in training mode and building it
        
        # Preprocessing similar to what we discussed: transforming rows into "sentences"
        self._preprocess()
        
    def _preprocess(self):
        # 1. Fill NaNs
        self.data['Age'] = self.data['Age'].fillna(self.data['Age'].median())
        self.data['Fare'] = self.data['Fare'].fillna(self.data['Fare'].median())
        self.data['Embarked'] = self.data['Embarked'].fillna(self.data['Embarked'].mode()[0])
        
        # 2. Binning Continuous Variables (Age, Fare) to make them "tokens"
        # We use qcut to get roughly equal-sized bins
        # We store these as strings initially to treat them like categories
        self.data['Age_Bin'] = pd.qcut(self.data['Age'], q=10, labels=False, duplicates='drop').astype(str)
        self.data['Fare_Bin'] = pd.qcut(self.data['Fare'], q=10, labels=False, duplicates='drop').astype(str)
        
        # 3. Features to use in our "sentence"
        # Order matters! This is our "syntax"
        self.features = ['Pclass', 'Sex', 'Age_Bin', 'SibSp', 'Parch', 'Fare_Bin', 'Embarked']
        
        # 4. Build Vocabulary (Global mapping of Feature_Value -> Unique Integer ID)
        if self.is_train:
            self.vocab = {'<PAD>': 0, '<CLS>': 1} # Special tokens if needed, starting ID at 2
            next_id = 2
            for feat in self.features:
                # Add a prefix to make values unique across columns (e.g. Pclass_1 vs SibSp_1)
                unique_vals = self.data[feat].unique()
                for val in unique_vals:
                    token = f"{feat}_{val}"
                    if token not in self.vocab:
                        self.vocab[token] = next_id
                        next_id += 1
                        
        # 5. Convert data to sequences of IDs
        self.sequences = []
        self.targets = []
        
        for _, row in self.data.iterrows():
            seq = []
            # Optional: Add CLS token at start (like BERT) - good practice for classification
            # seq.append(self.vocab['<CLS>'])
            
            for feat in self.features:
                val = row[feat]
                token = f"{feat}_{val}"
                if token in self.vocab:
                    seq.append(self.vocab[token])
                else:
                    # Handle unknown tokens (for test set)? taking a simple approach for now
                    # In a real scenario, we'd have an <UNK> token
                    seq.append(self.vocab.get('<UNK>', 0)) 
            
            self.sequences.append(torch.tensor(seq, dtype=torch.long))
            
            if 'Survived' in self.data.columns:
                self.targets.append(torch.tensor(row['Survived'], dtype=torch.float32))
            else:
                self.targets.append(torch.tensor(-1)) # Placeholder

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]

    def get_vocab_size(self):
        return len(self.vocab)

# Quick test
if __name__ == "__main__":
    # Adjust path if needed
    train_path = r"c:\Users\pierr\Desktop\Ml\Nouveau dossier\First-HomeMade-Transformers\data\train.csv"
    if os.path.exists(train_path):
        ds = TitanicSequenceDataset(train_path)
        print(f"Vocab Size: {ds.get_vocab_size()}")
        print(f"Sample sequence: {ds[0][0]}")
        print(f"Sample target: {ds[0][1]}")
    else:
        print("Data file not found, please check path.")
