import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl

class BrainTumorDataModule(pl.LightningDataModule):
    def __init__(self, train_dataset, val_dataset, preprocess, label2id, batch_size=16, num_workers=0):
        super().__init__()
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.preprocess = preprocess
        self.label2id = label2id
        self.batch_size = batch_size
        self.num_workers = num_workers
    
    def collate_fn(self, batch):
        """Custom collate function to transform PIL images to tensors."""
        images = [self.preprocess(item['image']) for item in batch]
        labels = [self.label2id[item['labels']] for item in batch]
        
        pixel_values = torch.stack(images)
        labels = torch.tensor(labels, dtype=torch.long)
        
        return {
            'pixel_values': pixel_values,
            'labels': labels
        }
    
    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn
        )
    
    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn
        )

