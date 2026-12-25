"""
Loades the pnemonia dataset from kaggle onto your computer. 
This file contains the paths to the datasets on your computer.
OBS! every groupmember has their own individual path so DO NOT hardcode the path name.
"""

import kagglehub
from pathlib import Path
from torchvision.datasets import ImageFolder
import os
import torch
from data_functions import images_in_class_check, combine_datasets, subset_to_imagefolder, calc_weigths


# Download latest version onto computer
path = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")

print("Path to dataset files:", path)

print(os.listdir(path))  # list content of downloaded folder

# Create a path to the chest_xray folder
data_path = Path(path) / "chest_xray"

# Inspect the contents of the chest_xray folder
print(os.listdir(data_path))

# Dataset Objects
old_train_data = ImageFolder(data_path / "train")
old_val_data = ImageFolder(data_path / "val")
test_data = ImageFolder(data_path / "test")

#each datapoint in x_data looks like (image, label)
#To acess e.g the first image, label pair write "image, label = train_data[0]"


"""
Cleaning dataset: Create a new train and validation split and
create class weigths
"""

images_in_class_check(old_train_data)
images_in_class_check(old_val_data)

"""Implemintations"""

train_data, val_data = combine_datasets(old_train_data, old_val_data, 0.8)

#Turn subset class back to ImageFolder class
train_data = subset_to_imagefolder(train_data, old_train_data, old_val_data)
val_data = subset_to_imagefolder(val_data, old_train_data, old_val_data)

# Check dataset sizes
print("Training images:", len(train_data))
print("Validation images:", len(val_data))
print("")
images_in_class_check(train_data)
images_in_class_check(val_data)
print("")
print(train_data.class_to_idx)

normal_weights = calc_weigths(0, train_data)
pneu_weigths = calc_weigths(1, train_data)

print("normal", normal_weights, ", pneu", pneu_weigths)


"""Save ImageFolder objects to files"""

# Path to the folder containing dataset.py
save_path = Path(__file__).parent / "dataset_files"

save_path.mkdir(exist_ok=True)

# Save dataset objects
torch.save(train_data, save_path / "train_data.pt")
torch.save(val_data, save_path / "val_data.pt")
torch.save(test_data, save_path / "test_data.pt")

# Save class weights
torch.save(normal_weights, save_path / "normal_weights.pt")
torch.save(pneu_weigths, save_path / "pneu_weigths.pt")