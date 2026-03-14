import json
from collections import defaultdict
from typing import Dict, List, Optional, Union
import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset
from sklearn.model_selection import train_test_split

def map_labels(x):
    """Maps the complex label JSON string to a simple class name."""
    try:
        # Some labels might be double-encoded or already objects
        label_data = x["labels"]
        if isinstance(label_data, str):
            label_data = json.loads(json.loads(label_data))
        x["labels"] = list(label_data.keys())[0]
    except Exception:
        pass
    return x

def group_by_study_id(dataset: Dataset) -> Dict[str, List[Dict]]:
    """Group images by study_id to prevent data leakage."""
    study_groups = defaultdict(list)
    for item in dataset:
        study_groups[item["study_id"]].append(item)
    return dict(study_groups)

def get_study_label(study_group: List[Dict]) -> str:
    """Get the dominant label for a study group."""
    label_counts = defaultdict(int)
    for item in study_group:
        label = item["labels"]
        label_counts[label] += 1
    return max(label_counts.items(), key=lambda x: x[1])[0]

def create_split(
    dataset: Dataset, 
    val_size: Union[float, int] = 0.2, 
    random_state: Optional[int] = 42
) -> DatasetDict:
    """
    Create train-val split while keeping same study_id together.
    """
    # Group data by study_id
    study_groups = group_by_study_id(dataset)
    
    # Create study-level information
    study_info = [
        (study_id, get_study_label(group), len(group)) 
        for study_id, group in study_groups.items()
    ]
    
    study_df = pd.DataFrame(study_info, columns=["study_id", "label", "group_size"])
    
    # Calculate validation proportion
    if isinstance(val_size, int):
        val_proportion = val_size / len(dataset)
    else:
        val_proportion = val_size
    
    # Stratified split at study level
    train_studies, val_studies = train_test_split(
        study_df["study_id"],
        test_size=val_proportion,
        random_state=random_state,
        stratify=study_df["label"]
    )
    
    train_studies_set = set(train_studies)
    
    # Create splits
    train_indices = [
        i for i, item in enumerate(dataset) 
        if item["study_id"] in train_studies_set
    ]
    val_indices = [
        i for i, item in enumerate(dataset) 
        if item["study_id"] not in train_studies_set
    ]
    
    train_dataset = dataset.select(train_indices)
    val_dataset = dataset.select(val_indices)
    
    print("\n=== Split Statistics ===")
    print(f"Total studies: {len(study_groups)}")
    print(f"Total images: {len(dataset)}")
    print(f"Train studies: {len(train_studies)} | Train images: {len(train_dataset)}")
    print(f"Val studies: {len(val_studies)} | Val images: {len(val_dataset)}")
    
    return DatasetDict({
        "train": train_dataset,
        "validation": val_dataset
    })

def load_brain_tumor_dataset(dataset_name="lion-ai/umie_datasets", config="brain_tumor_classification"):
    """Loads and preprocesses the brain tumor dataset."""
    dataset = load_dataset(dataset_name, config, split='train')
    dataset = dataset.map(map_labels, batched=False)
    return dataset

