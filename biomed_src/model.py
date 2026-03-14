import torch
import torch.nn as nn
import pytorch_lightning as pl
from torchmetrics import Accuracy, F1Score

class BiomedCLIPClassifier(pl.LightningModule):
    def __init__(
        self, 
        clip_model, 
        num_classes, 
        learning_rate=1e-4,
        weight_decay=0.01,
        freeze_backbone=False
    ):
        super().__init__()
        self.save_hyperparameters(ignore=['clip_model'])
        
        self.visual = clip_model.visual
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.num_classes = num_classes
        
        # Freeze backbone if specified
        if freeze_backbone:
            for param in self.visual.parameters():
                param.requires_grad = False
        
        # Get embedding dimension
        with torch.no_grad():
            # Standard BiomedCLIP resolution
            dummy_input = torch.randn(1, 3, 224, 224)
            if next(self.visual.parameters()).is_cuda:
                dummy_input = dummy_input.cuda()
            embedding_dim = self.visual(dummy_input).shape[-1]
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Metrics
        self.train_acc = Accuracy(task='multiclass', num_classes=num_classes)
        self.val_acc = Accuracy(task='multiclass', num_classes=num_classes)
        self.val_f1 = F1Score(task='multiclass', num_classes=num_classes, average='weighted')
    
    def forward(self, x):
        # Extract features
        features = self.visual(x)
        # Classify
        logits = self.classifier(features)
        return logits
    
    def training_step(self, batch, batch_idx):
        images = batch['pixel_values']
        labels = batch['labels']
        
        logits = self(images)
        loss = self.criterion(logits, labels)
        
        # Calculate accuracy
        preds = torch.argmax(logits, dim=1)
        acc = self.train_acc(preds, labels)
        
        # Log metrics
        self.log('train_loss', loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log('train_acc', acc, prog_bar=True, on_step=False, on_epoch=True)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        images = batch['pixel_values']
        labels = batch['labels']
        
        logits = self(images)
        loss = self.criterion(logits, labels)
        
        # Calculate metrics
        preds = torch.argmax(logits, dim=1)
        acc = self.val_acc(preds, labels)
        f1 = self.val_f1(preds, labels)
        
        # Log metrics
        self.log('val_loss', loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log('val_acc', acc, prog_bar=True, on_step=False, on_epoch=True)
        self.log('val_f1', f1, prog_bar=True, on_step=False, on_epoch=True)
        
        return {'val_loss': loss, 'preds': preds, 'labels': labels}
    
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(), 
            lr=self.learning_rate, 
            weight_decay=self.weight_decay
        )
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=10,
            eta_min=1e-6
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch',
                'frequency': 1
            }
        }

