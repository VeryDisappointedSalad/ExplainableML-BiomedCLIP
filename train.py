import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger
from open_clip import create_model_from_pretrained
import shutil
import argparse
import os
from datetime import datetime

from biomed_src.dataset import load_brain_tumor_dataset, create_split
from biomed_src.model import BiomedCLIPClassifier
from biomed_src.train_utils import BrainTumorDataModule

def get_args():
    parser = argparse.ArgumentParser(description="Finetune BiomedCLIP for Brain Tumor Classification")
    parser.add_argument("--model_id", type=str, default='hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224', help="HuggingFace model ID")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--freeze_backbone", action="store_true", help="Freeze the BiomedCLIP vision backbone")
    parser.add_argument("--output_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--num_workers", type=int, default=0, help="Number of dataloader workers")
    return parser.parse_args()

def train(args):
    # 1. Setup
    pl.seed_everything(args.seed)
    
    # 2. Load Dataset
    print("Loading dataset...")
    full_dataset = load_brain_tumor_dataset()
    splits = create_split(full_dataset, random_state=args.seed)
    
    unique_labels = sorted(list(set(full_dataset["labels"])))
    label2id = {label: idx for idx, label in enumerate(unique_labels)}
    num_classes = len(unique_labels)

    # 3. Load Model
    print(f"Loading BiomedCLIP model: {args.model_id}")
    model, preprocess = create_model_from_pretrained(args.model_id)

    # 4. Initialize DataModule
    data_module = BrainTumorDataModule(
        train_dataset=splits['train'],
        val_dataset=splits['validation'],
        preprocess=preprocess,
        label2id=label2id,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )

    # 5. Initialize Classifier
    classifier = BiomedCLIPClassifier(
        clip_model=model,
        num_classes=num_classes,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        freeze_backbone=args.freeze_backbone
    )

    # 6. Trainer Setup
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(run_dir, exist_ok=True)
    print(f"Checkpoints will be saved to: {run_dir}")

    logger = CSVLogger('lightning_logs', name='biomedclip_brain_tumor', version=timestamp)
    checkpoint_callback = ModelCheckpoint(
        monitor='val_acc',
        dirpath=run_dir,
        filename='biomedclip-{epoch:02d}-{val_acc:.4f}',
        save_top_k=3,
        mode='max',
        save_last=True
    )

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator='auto',
        devices=1,
        callbacks=[
            checkpoint_callback, 
            EarlyStopping(monitor='val_loss', patience=5), 
            LearningRateMonitor(logging_interval='epoch')
        ],
        logger=logger,
        precision='16-mixed' if torch.cuda.is_available() else 32
    )

    # 7. Train
    print("Starting training...")
    trainer.fit(classifier, data_module)
    
    # 8. Save Best Checkpoint as best.ckpt
    if checkpoint_callback.best_model_path:
        best_path = os.path.join(run_dir, "best.ckpt")
        shutil.copy(checkpoint_callback.best_model_path, best_path)
        print(f"Best model also saved as: {best_path}")
        
    print(f"Training complete. Best model saved at: {checkpoint_callback.best_model_path}")

if __name__ == "__main__":
    args = get_args()
    train(args)

