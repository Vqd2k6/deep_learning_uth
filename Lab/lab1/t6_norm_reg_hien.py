import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


SEED = 42
BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 0.01

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

possible_lab_dirs = [Path.cwd(), Path.cwd() / "Lab" / "lab1"]
LAB_DIR = next(
    (path for path in possible_lab_dirs if path.name == "lab1" and (path / "README.md").exists()),
    Path.cwd()
)

DATA_DIR = LAB_DIR / "data"
OUTPUT_DIR = LAB_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Device:", DEVICE)
print("Lab directory:", LAB_DIR.name)
print("Output directory:", OUTPUT_DIR.name)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed()


raw_train_dataset = datasets.FashionMNIST(
    root=DATA_DIR,
    train=True,
    download=True,
    transform=transforms.ToTensor()
)

raw_test_dataset = datasets.FashionMNIST(
    root=DATA_DIR,
    train=False,
    download=True,
    transform=transforms.ToTensor()
)

train_mean = raw_train_dataset.data.float().mean().item() / 255.0
train_std = raw_train_dataset.data.float().std(unbiased=False).item() / 255.0

print("Training mean:", train_mean)
print("Training std:", train_std)
print("Training samples:", len(raw_train_dataset))
print("Testing samples:", len(raw_test_dataset))


transform_baseline = transforms.ToTensor()

transform_normalize = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((train_mean,), (train_std,))
])

def create_dataloaders(transform):
    train_dataset = datasets.FashionMNIST(
        root=DATA_DIR,
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.FashionMNIST(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=transform
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0
    )

    train_eval_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_loader, train_eval_loader, test_loader


class FashionMNISTModel(nn.Module):
    def __init__(self, dropout_rate=0.0):
        super().__init__()

        layers = [
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU()
        ]

        if dropout_rate > 0:
            layers.append(nn.Dropout(dropout_rate))

        layers.extend([
            nn.Linear(256, 128),
            nn.ReLU()
        ])

        if dropout_rate > 0:
            layers.append(nn.Dropout(dropout_rate))

        layers.append(nn.Linear(128, 10))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


criterion = nn.CrossEntropyLoss()

def evaluate_model(model, data_loader):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    average_loss = total_loss / total
    accuracy = 100.0 * correct / total

    return average_loss, accuracy


def train_experiment(
    experiment_name,
    transform,
    dropout_rate=0.0,
    weight_decay=0.0,
    save_baseline=False
):
    set_seed(SEED)

    train_loader, train_eval_loader, test_loader = create_dataloaders(transform)

    model = FashionMNISTModel(dropout_rate=dropout_rate).to(DEVICE)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=0,
        weight_decay=weight_decay
    )

    history = {
        "train_loss": [],
        "test_loss": [],
        "test_accuracy": []
    }

    start_time = time.perf_counter()

    for epoch in range(EPOCHS):
        model.train()

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        train_loss, _ = evaluate_model(model, train_eval_loader)
        test_loss, test_accuracy = evaluate_model(model, test_loader)

        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)
        history["test_accuracy"].append(test_accuracy)

        print(
            f"{experiment_name} | Epoch {epoch + 1}/{EPOCHS} "
            f"| Train Loss: {train_loss:.4f} "
            f"| Test Loss: {test_loss:.4f} "
            f"| Test Accuracy: {test_accuracy:.2f}%"
        )

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    training_time = time.perf_counter() - start_time

    result = {
        "Experiment": experiment_name,
        "Train Loss": history["train_loss"][-1],
        "Test Loss": history["test_loss"][-1],
        "Best Test Loss": min(history["test_loss"]),
        "Test Accuracy (%)": history["test_accuracy"][-1],
        "Training Time (s)": training_time
    }

    if save_baseline:
        checkpoint_path = OUTPUT_DIR / "t6_baseline_state_dict.pth"
        torch.save(model.state_dict(), checkpoint_path)

        reloaded_model = FashionMNISTModel(dropout_rate=0.0).to(DEVICE)
        reloaded_model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE, weights_only=True))
        reloaded_model.eval()
        model.eval()

        sample_images, _ = next(iter(test_loader))
        sample_images = sample_images[:8].to(DEVICE)

        with torch.no_grad():
            original_output = model(sample_images)
            reloaded_output = reloaded_model(sample_images)

        result["Save/Load Match"] = torch.allclose(
            original_output,
            reloaded_output,
            atol=1e-6
        )

    return model, history, result


experiments = [
    {"name": "Baseline", "transform": transform_baseline, "dropout_rate": 0.0, "weight_decay": 0.0},
    {"name": "Normalize", "transform": transform_normalize, "dropout_rate": 0.0, "weight_decay": 0.0},
    {"name": "Dropout 0.2", "transform": transform_baseline, "dropout_rate": 0.2, "weight_decay": 0.0},
    {"name": "Dropout 0.5", "transform": transform_baseline, "dropout_rate": 0.5, "weight_decay": 0.0},
    {"name": "Weight Decay 1e-4", "transform": transform_baseline, "dropout_rate": 0.0, "weight_decay": 1e-4}
]

all_histories = {}
all_results = []
trained_models = {}

for experiment in experiments:
    model, history, result = train_experiment(
        experiment_name=experiment["name"],
        transform=experiment["transform"],
        dropout_rate=experiment["dropout_rate"],
        weight_decay=experiment["weight_decay"],
        save_baseline=experiment["name"] == "Baseline"
    )

    all_histories[experiment["name"]] = history
    all_results.append(result)
    trained_models[experiment["name"]] = model


results_df = pd.DataFrame(all_results)
print(results_df.round(4).to_string(index=False))

results_path = OUTPUT_DIR / "t6_norm_reg_results.csv"
results_df.to_csv(results_path, index=False)
print("Saved results to:", results_path.relative_to(LAB_DIR))


fig, axes = plt.subplots(1, 2, figsize=(16, 5))

for experiment_name, history in all_histories.items():
    epochs = range(1, EPOCHS + 1)
    axes[0].plot(epochs, history["train_loss"], marker="o", label=experiment_name)
    axes[1].plot(epochs, history["test_loss"], marker="o", label=experiment_name)

axes[0].set_title("Training Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].grid(True)
axes[0].legend()

axes[1].set_title("Test Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].grid(True)
axes[1].legend()

plt.tight_layout()

loss_plot_path = OUTPUT_DIR / "t6_norm_reg_loss.png"
plt.savefig(loss_plot_path, dpi=200, bbox_inches="tight")
plt.show()

print("Saved loss chart to:", loss_plot_path.relative_to(LAB_DIR))
