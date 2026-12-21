import numpy as np
from torch.utils.data import ConcatDataset, random_split
import copy
import torch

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


# new combined dataset
def combine_datasets(dataset1, dataset2, split_size):
    concat_dataset = ConcatDataset([dataset1, dataset2])

    # use random_split
    train_size = int(len(concat_dataset)*split_size) # x% of the concated dataset
    val_size = int(len(concat_dataset) - train_size)

    subset1, subset2 = random_split(
        concat_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    return subset1, subset2  # datasets with Subset objects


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