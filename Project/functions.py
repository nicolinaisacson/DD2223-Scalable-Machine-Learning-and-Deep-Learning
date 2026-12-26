"""
Delad functions för alla experiment: transforms, dataloaders, training och evaluation.
(classifier-only, partial, full, LoRA) ska använda samma  functions
"""

import copy
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]  # label 0, 1

# The pre-trained models expect images normalized with the ImageNet statistics
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


"""Setup"""


def set_seed(seed=42):  # call before creating each model, so that every run starts the same way
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available(): 
        return torch.device("mps")
    return torch.device("cpu")


"""Data"""


def get_transforms(train, image_size=224):
    steps = [transforms.Resize((image_size, image_size))]

    if train:
        # Small changes only. No horizontal flip, since it would put the heart on the wrong side
        steps.append(transforms.RandomAffine(degrees=7, translate=(0.05, 0.05), scale=(0.95, 1.05)))

    steps.append(transforms.ToTensor())
    steps.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))

    return transforms.Compose(steps)


def get_dataloaders(train_data, val_data, test_data, batch_size=32, num_workers=4, augment=True, seed=42):
    def with_transform(dataset, transform):
        dataset = copy.copy(dataset)  # copy, so that the original dataset still returns images
        dataset.transform = transform
        return dataset

    settings = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "persistent_workers": num_workers > 0,
        "pin_memory": torch.cuda.is_available(),
    }

    return {
        "train": DataLoader(
            with_transform(train_data, get_transforms(train=augment)),
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
            **settings,
        ),
        "val": DataLoader(with_transform(val_data, get_transforms(train=False)), shuffle=False, **settings),
        "test": DataLoader(with_transform(test_data, get_transforms(train=False)), shuffle=False, **settings),
    }


def extract_features(model, loader, device):
    all_features = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)

            # Pass images through ResNet-18
            features = model(images)

            # Save extracted features and corresponding labels
            all_features.append(features.cpu())
            all_labels.append(labels.cpu())

    # Combine all batches into NumPy arrays
    X = torch.cat(all_features).numpy()
    y = torch.cat(all_labels).numpy()

    return X, y


"""Measurements"""


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total, "trainable_params": trainable, "trainable_%": 100 * trainable / total}


def synchronize(device):  # wait for the GPU to finish, otherwise the measured times are wrong
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def allocated_memory_mb(device):
    """
    cuda: the real peak since the last reset.
    mps: memory in use right now (there is no peak counter), so the peak is approximate.
    Only compare values measured on the same type of device.
    """
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1024**2
    if device.type == "mps":
        return torch.mps.current_allocated_memory() / 1024**2
    return float("nan")


"""Evaluation"""


@torch.no_grad()
def evaluate(model, loader, device, criterion=None):
    """
    Returns a dict with loss, metrics, confusion matrix and inference time.
    Precision, recall and F1 are for PNEUMONIA. macro_f1 is the mean F1 of both classes.
    """
    model.to(device).eval()
    all_labels, all_predictions = [], []
    loss_sum, weight_sum = 0.0, 0.0
    inference_time, timed_images = 0.0, 0

    for batch_number, (images, labels) in enumerate(loader):
        images = images.to(device)

        synchronize(device)
        start = time.perf_counter()
        outputs = model(images)
        synchronize(device)

        if batch_number > 0:  # the first batch is slower (warm-up), so not timed
            inference_time += time.perf_counter() - start
            timed_images += len(images)

        if criterion is not None:
            # CrossEntropyLoss divides by the sum of the class weights in the batch, so weight the mean the same way
            batch_weight = len(labels) if criterion.weight is None else criterion.weight.cpu()[labels].sum().item()
            loss_sum += criterion(outputs, labels.to(device)).item() * batch_weight
            weight_sum += batch_weight

        all_labels.extend(labels.tolist())
        all_predictions.extend(outputs.argmax(dim=1).tolist())

    results = compute_metrics(all_labels, all_predictions)
    results["loss"] = loss_sum / weight_sum if criterion is not None else float("nan")
    # Forward pass only
    results["inference_ms_per_image"] = 1000 * inference_time / timed_images if timed_images else float("nan")

    return results


def compute_metrics(labels, predictions):  # Går också med logistic regression baseline
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
        "macro_f1": f1_score(labels, predictions, average="macro", labels=[0, 1], zero_division=0),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]),
    }


"""Training"""


def set_train_mode(model):
    """
    model.train(), but frozen BatchNorm layers stay in eval mode.
    Otherwise their running mean/variance would change even though the layers are frozen.
    """
    model.train()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            parameters = list(module.parameters())
            if parameters and not any(p.requires_grad for p in parameters):
                module.eval()


def train_model(model, loaders, class_weights, device, epochs=5, lr=1e-3, weight_decay=1e-4):
    """
    Trains the parameters with requires_grad=True, so freeze layers BEFORE calling this function.
    The model gets the weights from the epoch with the best macro F1 on the validation set.
    The test set is never used here.

    class_weights: tensor [normal_weight, pneumonia_weight]
    Returns (model, history, stats)
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.as_tensor(class_weights, dtype=torch.float32).to(device))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history = []
    best_f1, best_epoch, best_state = -1.0, 0, None
    train_time, compute_time, peak_memory = 0.0, 0.0, 0.0

    for epoch in range(1, epochs + 1):
        set_train_mode(model)
        loss_sum, num_images = 0.0, 0
        epoch_start = time.perf_counter()

        for images, labels in loaders["train"]:
            images, labels = images.to(device), labels.to(device)

            synchronize(device)
            step_start = time.perf_counter()

            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            if device.type == "mps":  # memory is highest here, before backward frees the activations
                peak_memory = max(peak_memory, allocated_memory_mb(device))
            loss.backward()
            optimizer.step()

            synchronize(device)
            compute_time += time.perf_counter() - step_start

            loss_sum += loss.item() * len(labels)
            num_images += len(labels)

        epoch_time = time.perf_counter() - epoch_start
        train_time += epoch_time

        val = evaluate(model, loaders["val"], device, criterion)
        history.append({
            "epoch": epoch,
            "train_loss": loss_sum / num_images,
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"],
        })
        print(
            f"Epoch {epoch}/{epochs}  train loss {loss_sum / num_images:.4f}  val loss {val['loss']:.4f}  "
            f"val accuracy {val['accuracy']:.4f}  val macro F1 {val['macro_f1']:.4f}  ({epoch_time:.0f} s)"
        )

        if val["macro_f1"] > best_f1:
            best_f1, best_epoch = val["macro_f1"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if device.type != "mps":
        peak_memory = allocated_memory_mb(device)

    model.load_state_dict(best_state)

    stats = {
        **count_parameters(model),
        "best_epoch": best_epoch,
        "train_time_s": train_time,  # includes loading images, not validation
        "compute_time_s": compute_time,  # forward, backward and optimizer only. Best for comparing strategies
        "peak_memory_mb": peak_memory,
    }

    return model, history, stats


"""Plots"""


def plot_history(history, title=""):
    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(epochs, [h["train_loss"] for h in history], marker="o", label="train")
    ax1.plot(epochs, [h["val_loss"] for h in history], marker="o", label="validation")
    ax1.set(xlabel="Epoch", ylabel="Loss")
    ax1.legend()

    ax2.plot(epochs, [h["val_macro_f1"] for h in history], marker="o")
    ax2.set(xlabel="Epoch", ylabel="Validation macro F1")

    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(results, title=""):
    display = ConfusionMatrixDisplay(results["confusion_matrix"], display_labels=CLASS_NAMES)
    display.plot(cmap="Blues", colorbar=False)
    display.ax_.set_title(title)
    return display.figure_
