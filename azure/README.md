# Azure ML version: CNN on the full CIFAR-10 dataset

The local pipeline in [`../src/train.py`](../src/train.py) deliberately uses
classic machine learning (pixels + PCA + SVM) on a 12,000-image subset and
reaches a measured **49.6% test accuracy**. This folder contains the
deep-learning upgrade path: a convolutional neural network trained on the
**full** 50,000-image CIFAR-10 training set as an **Azure Machine Learning**
command job, with MLflow metric tracking.

> **Status: ready-to-run, not run live.** This code was written and
> syntax-checked as part of the portfolio, but it has not been submitted to
> an Azure workspace, so no CNN accuracy is claimed anywhere in this repo.
> Running it requires your own Azure subscription (GPU compute is billed by
> Microsoft).

## What is here

| File | Purpose |
|---|---|
| `train_cnn.py` | PyTorch training script: VGG-style CNN (64→128→256 channels), random-crop/flip augmentation, AdamW + cosine learning-rate schedule, label smoothing, per-epoch test evaluation, MLflow logging when available. Also runs locally anywhere PyTorch is installed. |
| `submit_job.py` | Submits `train_cnn.py` as an Azure ML command job using the Azure ML SDK v2. Builds the job environment from `requirements-azure.txt` on a CUDA base image. |
| `requirements-azure.txt` | Dependencies for the job environment (PyTorch, torchvision, MLflow, Azure ML SDK). Not needed for the local pipeline. |

## Configuration

Nothing about a specific subscription is hard-coded. `submit_job.py` reads:

| Environment variable | Required | Default |
|---|---|---|
| `AZURE_SUBSCRIPTION_ID` | yes | — |
| `AZURE_RESOURCE_GROUP` | yes | — |
| `AZURE_WORKSPACE_NAME` | yes | — |
| `AZURE_COMPUTE_NAME` | no | `gpu-cluster` |
| `AZURE_EXPERIMENT_NAME` | no | `cifar10-cnn` |
| `EPOCHS` / `BATCH_SIZE` / `LEARNING_RATE` | no | `40` / `128` / `0.001` |

Authentication uses `DefaultAzureCredential` (e.g. `az login`, a service
principal, or a managed identity) — no keys or secrets in code.

## Run it

```bash
pip install azure-ai-ml azure-identity
az login
export AZURE_SUBSCRIPTION_ID=<your-subscription-id>
export AZURE_RESOURCE_GROUP=<your-resource-group>
export AZURE_WORKSPACE_NAME=<your-workspace>
export AZURE_COMPUTE_NAME=<your-gpu-cluster>
python azure/submit_job.py
```

The script prints the job name and Azure ML Studio URL. Training downloads
CIFAR-10 inside the job (the dataset is never committed), logs
`test_loss` / `test_accuracy` per epoch to MLflow, and saves the trained
weights as `outputs/cifar10_cnn.pt`, which Azure ML collects as a job output.

To sanity-check the training script without Azure (CPU works, slowly;
reduce the epochs):

```bash
pip install -r azure/requirements-azure.txt
python azure/train_cnn.py --epochs 2 --output-dir outputs
```

## Why a CNN should beat the local baseline

The local model's errors concentrate on look-alike categories (cat↔dog,
truck↔automobile) because pixel + PCA features capture global colour and
layout, not local structure. A CNN learns hierarchical spatial features
(edges → textures → parts → objects) directly from the full dataset, with
augmentation for position/scale invariance — the standard recipe that takes
CIFAR-10 accuracy far beyond classic methods in the published literature.
The fair comparison is built in: same dataset, same official test set,
accuracy reported the same way as the local 49.6% baseline.
