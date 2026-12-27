import numpy as np
from torch.utils.data import ConcatDataset, Subset
import copy
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Subset


def images_in_class_check(dataset_type):  # check amount on sampels in the classes for a ImageFolder type dataset
    labels = dataset_type.targets
    n_normal = labels.count(0)
    n_pneu = labels.count(1)
    print(f"number of normal training img: {n_normal}\nnumber of pneumonia training img: {n_pneu}\n")


def get_indices(dataset_type):  # Get indices for a class NOT USED
    normal_idx = []
    pneu_idx = []

    normal_label, pneu_label = dataset_type.class_to_idx.values()  # get class label 0, 1 without hardcoding

    for idx, label in enumerate(dataset_type):
        if label == normal_label:
            normal_idx.append(idx)
        elif label == pneu_label:
            pneu_idx.append(idx)

    return normal_idx, pneu_idx  # returns a lists with indices for each class

# Extract patient identifier from image filename
def get_patient_id(path):
    filename = Path(path).stem

    # Pneumonia images
    if filename.startswith("person"):
        return filename.split("_")[0]

    # Normal2 images
    elif filename.startswith("NORMAL2-IM-"):
        return "-".join(filename.split("-")[:3])

    # Normal images
    elif filename.startswith("IM-"):
        return "-".join(filename.split("-")[:2])

    else:
        raise ValueError(f"Unknown filename format: {filename}")

# Patient-level splitting based on filename-derived patient IDs.
# Train/validation ID overlap reduced from 487 to 0.
# Class distribution remains approximately unchanged.
# Original test set is unchanged, with some overlapping IDs just ca 50
def combine_datasets(dataset1, dataset2, split_size):
    concat_dataset = ConcatDataset([dataset1, dataset2])

    samples = dataset1.samples + dataset2.samples

    patient_ids = [
        get_patient_id(path)
        for path, label in samples
    ]

    splitter = GroupShuffleSplit(
        n_splits=1,
        train_size=split_size,
        random_state=42
    )

    train_indices, val_indices = next(
        splitter.split(samples, groups=patient_ids)
    )

    subset1 = Subset(concat_dataset, train_indices.tolist())
    subset2 = Subset(concat_dataset, val_indices.tolist())

    return subset1, subset2
   


def subset_to_imagefolder(subset, dataset1, dataset2):

    # Combine samples from both datasets
    samples = dataset1.samples + dataset2.samples

    # Create a copy of an ImageFolder object
    dataset = copy.deepcopy(dataset1)

    # Select samples belonging to the subset
    dataset.samples = []

    for i in subset.indices:
        dataset.samples.append(samples[i])

    # Get the corresponding labels
    dataset.targets = []

    for _, label in dataset.samples:
        dataset.targets.append(label)

    dataset.imgs = dataset.samples

    return dataset


def calc_weigths(class_num, dataset):  # 0 = Normal, 1 = pneumonia
    tot_labels = dataset.targets
    total_num_samples = len(tot_labels)  # total number of classes
    num_classes = len(dataset.classes)  # number of classes in dataset
    n_classes =  tot_labels.count(class_num)# num trainig sampels in pneu

    weights = total_num_samples / (num_classes * n_classes)

    return weights

from pathlib import Path

print(Path.cwd())

for file in Path.cwd().rglob("train_data.pt"):
    print(file.resolve())