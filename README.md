# Image Classification: Sorting Photos into Ten Categories

**By Oladayo Omotayo** · MSc Data Science, University of Aberdeen

Can a computer look at a small photo and say what is in it — a cat, a truck, a
ship? This project answers that question honestly: it builds a complete,
low-cost image-sorting system using classic machine learning, measures exactly
how well it works on photos it has never seen, looks closely at its mistakes,
and then sets out the cloud-based deep-learning version that would be the next
step if higher accuracy were needed.

**Headline result: 49.6% accuracy** on 3,000 unseen test images across
10 categories (random guessing would score 10%). The best model was a
support vector machine (SVM). That is a solid, cheap baseline — and, as
explained below, clear evidence of where classic methods reach their limit.

---

## In plain English

### The real-world problem

Businesses and researchers increasingly hold large photo collections that
someone has to sort by hand: product photos in a catalogue, wildlife images
from camera traps, inspection photos from a production line, documents and
receipts in an inbox. Automatic image classification — software that labels
each photo with a category — can triage that work, route items to the right
team, and flag the uncertain cases for a person to check. The business
question is always the same: *how accurate is it, where does it go wrong, and
is it good enough for the decision we want to automate?*

### The data used

This project uses **CIFAR-10**, a well-known public benchmark of 60,000 small
colour photos (each just 32×32 pixels — about the size of a postage stamp on
screen), evenly split across ten everyday categories: airplane, automobile,
bird, cat, deer, dog, frog, horse, ship and truck. It is a deliberately hard
test: the photos are tiny, the objects appear at different positions, sizes
and angles, and some categories look very alike.

To keep the local experiment fast and inexpensive, the models were trained on
a balanced subset of **12,000 images** and finally tested on **3,000 separate
images** they had never seen. The full dataset is downloaded by a script in
this repo; no image data is stored in the repository itself.

![One example photo per category](figures/example_grid.svg)

### How it works, step by step

![Workflow diagram](figures/workflow.svg)

1. **Collect labelled photos** — 12,000 example images, 1,200 per category,
   each already labelled with the correct answer.
2. **Shrink and summarise each photo** — every image is reduced to 16×16
   pixels and then compressed into 128 numbers that capture most of its
   visual variation (a technique called PCA). This keeps training fast on an
   ordinary computer, with no specialist graphics hardware.
3. **Try four different approaches** — four standard machine-learning methods
   (logistic regression, a support vector machine, a random forest, and a
   small neural network) each learn to map those numbers to a category.
4. **Pick the winner fairly** — the four approaches are compared on 2,000
   held-out photos that none of them trained on, so the comparison is honest.
5. **Final test on unseen photos** — the winning approach is retrained on all
   12,000 images and scored once on 3,000 completely separate test photos.

### What was found

- The **support vector machine won clearly**, scoring **49.6%** on the final
  test — roughly five times better than guessing, and about 6 percentage
  points ahead of the next-best approach.
- **Vehicles and distinct scenes are easiest**: automobiles (63% correctly
  identified), airplanes (57%) and ships (57%) scored highest.
- **Similar-looking animals are hardest**: cats (38%) and birds (39%) scored
  lowest. The single most common mistakes were dogs labelled as cats and cats
  labelled as dogs (62 of each), followed by trucks labelled as automobiles
  (61) — exactly the confusions a person might make glancing at a tiny,
  blurry photo.
- The small neural network did **not** beat the SVM. Without the ability to
  learn visual patterns directly from the image (which is what deep-learning
  "convolutional" networks do), simply adding a neural network on top of
  summarised pixels is not enough.

![The four approaches compared on held-out validation photos](figures/model_comparison.svg)

### What this means for a business decision

- **Good enough for triage, not for unsupervised decisions.** At ~50%
  accuracy across ten categories, a system like this can pre-sort a photo
  backlog, prioritise queues, and route work — but a person should still
  confirm anything consequential, especially where categories look alike.
- **It is a cheap, honest baseline.** It trains on a normal computer with free
  software and no cloud bill. Any fancier system a vendor proposes should
  have to beat this number, measured the same fair way, to justify its cost.
- **The errors tell you where to invest.** The mistakes concentrate on
  look-alike categories, so the fixes are better images (larger, sharper),
  more training examples of the hard categories, or a deep-learning model
  that learns visual features directly. This repo includes that next step:
  a ready-to-run convolutional neural network (CNN) training job for
  **Microsoft Azure Machine Learning** (see [`azure/`](azure/)), which uses
  the full 50,000-image training set and cloud GPU compute. It has not been
  run live for this portfolio piece, so no accuracy is claimed for it —
  published CNN results on CIFAR-10 are far above the classic-method level
  shown here, which is precisely why it is the recommended upgrade path when
  accuracy matters more than cost.

---

## Technical detail

### Dataset

- **CIFAR-10** (Krizhevsky, Nair & Hinton, 2009), official 50,000 train /
  10,000 test split, 32×32×3 colour images, 10 balanced classes.
- Downloaded from the University of Toronto
  (<https://www.cs.toronto.edu/~kriz/cifar.html>) by
  [`src/download_data.py`](src/download_data.py), which verifies the archive
  MD5 (`c58f30108f718f92721af3b95e74349a`). The `data/` directory is
  git-ignored; the dataset is **not redistributed** in this repository
  (a handful of 32×32 thumbnails appear in the figures for illustration).
- **Attribution:** Alex Krizhevsky, Vinod Nair and Geoffrey Hinton,
  "Learning Multiple Layers of Features from Tiny Images", 2009. Please cite
  that work if you use the dataset.
- Subsets used here (seed 42, stratified): 12,000-image training pool
  (1,200/class), split 10,000 train / 2,000 validation for model comparison;
  3,000-image test subset (300/class) from the official test set.

### Exploratory analysis

Channel means in the training subset are R 124.7, G 122.6, B 113.6
(standard deviations ≈ 62–67), i.e. no dominant colour cast to exploit.
Averaging each class shows why pixel-template methods struggle: objects are
unaligned in position, scale and pose, so the mean images blur into
background colours (sky blue for airplane/ship, green-brown for animals).

![Mean image per class](figures/mean_images.svg)

![Colour-channel intensity distributions](figures/channel_distributions.svg)

### Features and models

The local environment intentionally has no deep-learning framework and no
scikit-image, so features are hand-crafted from pixels:

1. 2×2 block-average downsampling: 32×32×3 → 16×16×3 = **768 colour-pixel
   features**, scaled to [0, 1]. Colour is retained because it carries real
   signal (e.g. frogs, sky, sea).
2. `StandardScaler`, then **PCA to 128 whitened components**, which retain
   **95.7%** of the variance.
3. One of four classifiers, each in an sklearn `Pipeline` so the scaler and
   PCA are fitted on training data only (no leakage):

| Model | Validation accuracy | Validation macro-F1 |
|---|---|---|
| Logistic regression (C=1) | 36.8% | 0.365 |
| Random forest (400 trees) | 43.2% | 0.426 |
| MLP (one hidden layer, 256 units) | 44.0% | 0.441 |
| **SVM (RBF kernel, C=10)** | **49.1%** | **0.491** |

Validation = 2,000 held-out images from the training pool. The SVM was then
retrained on all 12,000 images and evaluated once on the test subset.

### Test results (SVM, n = 3,000)

**Accuracy 49.6% · macro-F1 0.498** (chance = 10%).

| Class | Precision | Recall | F1 |
|---|---|---|---|
| airplane | 0.584 | 0.570 | 0.577 |
| automobile | 0.548 | 0.633 | 0.587 |
| bird | 0.408 | 0.393 | 0.401 |
| cat | 0.329 | 0.380 | 0.353 |
| deer | 0.457 | 0.427 | 0.441 |
| dog | 0.419 | 0.440 | 0.429 |
| frog | 0.603 | 0.517 | 0.557 |
| horse | 0.584 | 0.487 | 0.531 |
| ship | 0.620 | 0.567 | 0.592 |
| truck | 0.473 | 0.550 | 0.508 |

Full machine-readable results: [`results/metrics.json`](results/metrics.json).

![Confusion matrix on the test subset](figures/confusion_matrix.svg)

### Error analysis

The five most frequent confusions (of 300 test images per class):

| True label | Predicted | Count |
|---|---|---|
| dog | cat | 62 |
| cat | dog | 62 |
| truck | automobile | 61 |
| automobile | truck | 49 |
| deer | bird | 46 |

Errors are semantically sensible: they pair categories with similar shapes,
sizes and typical backgrounds at 32×32 resolution, rather than being random.
Cat precision (0.329) is the weakest cell — many other animals get labelled
"cat". This pattern is the signature of a feature representation (raw pixels
+ PCA) that captures global colour/layout but not local structure such as
ears, beaks or wheels; it is exactly what convolutional features address.

![Misclassified examples from the most common confusions](figures/misclassified_examples.svg)

### Limitations

- **Subset, not the full dataset:** 12,000 of 50,000 training images were
  used locally to keep CPU training tractable; more data would help every
  model, especially the MLP.
- **Resolution loss:** downsampling to 16×16 discards fine detail. It was a
  deliberate speed/accuracy trade-off; PCA retaining 95.7% of variance shows
  the bottleneck is feature *type*, not feature count.
- **No spatial features:** without scikit-image there are no HOG/texture
  descriptors, and without a deep-learning framework there are no learned
  convolutional features locally. Both are addressed by the Azure CNN path.
- **Single split:** model selection used one validation split (n=2,000) and
  the test subset is 3,000 of 10,000 images; differences of ~1–2 points
  should not be over-interpreted. The SVM's ~5-point margin is well outside
  that noise.
- Timings recorded in `results/metrics.json` come from a small shared VM and
  are not a hardware benchmark.

### Local model vs Azure CNN path

| | Local (this repo, run) | Azure ML ([`azure/`](azure/), ready-to-run) |
|---|---|---|
| Data | 12,000-image subset | Full 50,000 train / 10,000 test |
| Features | Hand-crafted pixels + PCA | Learned by the CNN end-to-end |
| Model | SVM (best of four classic models) | VGG-style CNN, augmentation, cosine LR |
| Compute | Ordinary CPU, free software | Azure ML GPU cluster (your subscription) |
| Tracking | `results/metrics.json` | MLflow via Azure ML |
| Result | **49.6% test accuracy (measured)** | Not run live — no result claimed |

The Azure code is complete and parameterised by environment variables
(subscription, resource group, workspace, compute, epochs, …) with no
hard-coded identifiers or credentials; see [`azure/README.md`](azure/README.md).

### Reproduce it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/download_data.py   # ~163 MB download into data/ (git-ignored)
python src/train.py           # regenerates figures/*.svg and results/metrics.json
```

Expect several minutes on a typical laptop CPU (the SVM and MLP dominate).
All randomness is seeded (`random_state=42`), so the headline numbers should
reproduce exactly on the same library versions.

### Repository structure

```
├── README.md
├── LICENSE                     # MIT (code); CIFAR-10 remains its creators'
├── requirements.txt            # local pipeline dependencies
├── src/
│   ├── download_data.py        # fetch + checksum-verify CIFAR-10
│   └── train.py                # EDA, model comparison, evaluation, figures
├── azure/
│   ├── README.md               # how to run the CNN job on Azure ML
│   ├── train_cnn.py            # PyTorch CNN (full dataset, augmentation)
│   ├── submit_job.py           # Azure ML SDK v2 command-job submission
│   └── requirements-azure.txt  # job environment dependencies
├── figures/                    # SVG figures used in this README
└── results/
    └── metrics.json            # full measured results
```

### Skills demonstrated

Python · scikit-learn pipelines · image feature engineering (pixel features,
PCA) · model comparison with held-out validation · confusion-matrix and
error analysis · reproducible data download with checksum verification ·
PyTorch CNN design · Azure Machine Learning job submission (SDK v2, MLflow
tracking, environment-variable configuration).

## Licence

Code in this repository is MIT-licensed (see [`LICENSE`](LICENSE)).
The CIFAR-10 dataset is not included and remains subject to its creators'
terms; it is downloaded from the original source at run time.
