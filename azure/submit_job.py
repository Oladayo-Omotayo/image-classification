"""Submit the CIFAR-10 CNN training script as an Azure ML command job.

Ready-to-run, but NOT run as part of this portfolio build: it requires an
Azure subscription with an Azure Machine Learning workspace and a compute
cluster. All configuration is read from environment variables — nothing
about a specific subscription is hard-coded.

Prerequisites
-------------
    pip install azure-ai-ml azure-identity
    az login                      # or use a service principal / managed identity

Environment variables
---------------------
    AZURE_SUBSCRIPTION_ID   (required)
    AZURE_RESOURCE_GROUP    (required)
    AZURE_WORKSPACE_NAME    (required)
    AZURE_COMPUTE_NAME      compute cluster name   (default: "gpu-cluster")
    AZURE_EXPERIMENT_NAME   experiment name        (default: "cifar10-cnn")
    EPOCHS / BATCH_SIZE / LEARNING_RATE            passed through to train_cnn.py

Usage
-----
    export AZURE_SUBSCRIPTION_ID=... AZURE_RESOURCE_GROUP=... AZURE_WORKSPACE_NAME=...
    python azure/submit_job.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from azure.ai.ml import MLClient, command
from azure.ai.ml.entities import Environment
from azure.identity import DefaultAzureCredential

HERE = Path(__file__).resolve().parent


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        sys.exit(f"Missing required environment variable: {name}")
    return value


def main() -> None:
    ml_client = MLClient(
        credential=DefaultAzureCredential(),
        subscription_id=require_env("AZURE_SUBSCRIPTION_ID"),
        resource_group_name=require_env("AZURE_RESOURCE_GROUP"),
        workspace_name=require_env("AZURE_WORKSPACE_NAME"),
    )

    # Environment is built by Azure ML from the pinned requirements file on a
    # CUDA-enabled base image; the first build takes a few minutes and is cached.
    environment = Environment(
        name="cifar10-cnn-env",
        description="PyTorch CNN training for CIFAR-10",
        image="mcr.microsoft.com/azureml/openmpi4.1.0-cuda11.8-cudnn8-ubuntu22.04",
        conda_file={
            "name": "cifar10-cnn-env",
            "channels": ["conda-forge", "defaults"],
            "dependencies": [
                "python=3.11",
                "pip",
                {"pip": (HERE / "requirements-azure.txt").read_text().splitlines()},
            ],
        },
    )

    epochs = os.getenv("EPOCHS", "40")
    batch_size = os.getenv("BATCH_SIZE", "128")
    learning_rate = os.getenv("LEARNING_RATE", "0.001")

    job = command(
        code=str(HERE),
        command=(
            "python train_cnn.py "
            f"--epochs {epochs} --batch-size {batch_size} "
            f"--learning-rate {learning_rate} "
            "--data-dir ./data --output-dir ./outputs"
        ),
        environment=environment,
        compute=os.getenv("AZURE_COMPUTE_NAME", "gpu-cluster"),
        experiment_name=os.getenv("AZURE_EXPERIMENT_NAME", "cifar10-cnn"),
        display_name="cifar10-cnn-training",
        description="VGG-style CNN on full CIFAR-10 (50k train / 10k test), "
                    "augmentation + cosine LR, MLflow-tracked.",
    )

    submitted = ml_client.jobs.create_or_update(job)
    print(f"Submitted job: {submitted.name}")
    print(f"Studio URL:    {submitted.studio_url}")


if __name__ == "__main__":
    main()
