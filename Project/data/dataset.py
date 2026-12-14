"""
Loades the pnemonia dataset from kaggle onto your computer. 
This file contains the paths to the datasets on your computer.
OBS! every groupmember has their own individual path so DO NOT hardcode the path name.
"""

import kagglehub
from pathlib import Path
from torchvision.datasets import ImageFolder
import os


# Download latest version onto computer
path = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")

print("Path to dataset files:", path)

print(os.listdir(path))  # list content of downloaded folder

# Create a path to the chest_xray folder
data_path = Path(path) / "chest_xray"

# Inspect the contents of the chest_xray folder
print(os.listdir(data_path))

# Dataset Objects
train_data = ImageFolder(data_path / "train")
val_data = ImageFolder(data_path / "val")
test_data = ImageFolder(data_path / "test")

"""
each datapoint in x_data looks like (image, label)
To acess e.g the first image, label pair write "image, label = train_data[0]"

"""