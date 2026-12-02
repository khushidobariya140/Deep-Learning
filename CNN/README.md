# CNN from Scratch — CIFAR-10 Image Classifier

> ## ✅ Project choice: **Project A — CNN from Scratch**
> Deep Learning · Practical Report 4 (PR 4) · Red & White Skill Education
> *(Project B — Teachable Machine — was not attempted.)*

**Dataset:** [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) — 60,000 colour images (32×32×3), 10 classes, 50,000 train / 10,000 test, loaded with `keras.datasets.cifar10.load_data()`.
**Classes:** Airplane · Automobile · Bird · Cat · Deer · Dog · Frog · Horse · Ship · Truck

## 🎥 Video
**Video explanation (face + screen):** `PASTE YOUR GOOGLE DRIVE / YOUTUBE LINK HERE`

## 📁 Repository structure
```
├── DL_PR4A.ipynb          # full notebook (Tasks A1–A6)
├── DL_PR4A.html           # HTML export of the executed notebook
├── requirements.txt
├── models/cifar10_cnn.h5  # trained custom CNN
├── plots/                 # all figures used below
└── README.md
```

## ⚙️ Setup
```bash
pip install -r requirements.txt
jupyter notebook DL_PR4A.ipynb      # Kernel → Restart & Run All
```
In the 2nd code cell, `FAST_MODE` selects the training budget:
- `FAST_MODE = False` → exact brief settings (100 / 20 / 10 epochs, all 50,000 images) — use a GPU or Google Colab.
- `FAST_MODE = True` → reduced CPU-friendly run (12,000 training images, 15 / 5 / 3 epochs). **The results in this README come from this reduced run**, so absolute accuracies are lower than a full run.

## 📚 Topics covered

### 1. CNN vs ANN (Task A1)
An MLP flattens the image and loses spatial structure; a CNN slides small learnable kernels over the 2-D image, giving translation invariance and **weight sharing** (a 3×3 filter reuses 9 weights at all 30×30 positions instead of 1,024 independent weights). The data is normalised to [0,1] and labels are one-hot encoded for `categorical_crossentropy`.

| | |
|---|---|
| ![samples](plots/01_sample_grid.png) | ![hist before](plots/02a_pixel_hist_before.png) ![hist after](plots/02b_pixel_hist_after.png) |

*Left: 5 samples per class (cat/dog and automobile/truck are the visually closest pairs). Right: pixel histograms before (0–255) and after (0–1) normalisation.*

### 2. Convolution, padding & strides (Task A2)
Manual convolution with `scipy.signal.convolve2d` and an edge kernel; VALID (30×30) vs SAME (32×32) padding and stride 1 vs 2 checked against the formulas `(n−k)/s+1` and `ceil(n/s)`; 16 feature maps of one Conv2D layer.

![manual convolution](plots/03_manual_convolution.png)
*Greyscale image and its 3×3 edge-detection output.*

![zero padding](plots/04_zero_padding.png)
*Zero padding with `np.pad` (SAME padding for a 3×3 kernel).*

![feature maps](plots/05_feature_maps.png)
*16 feature maps from one Conv2D layer, 4×4 grid.*

### 3. Pooling, Flatten, LeNet-5 & custom CNN (Task A3)
MaxPooling vs AveragePooling (32×32 → 16×16), Flatten (16×16×16 → 4096), **LeNet-5** built to spec (62,006 params; Conv1 = 456, Conv2 = 2,416, Dense120 = 48,120 verified by hand) and a **VGG-style custom CNN with 175,018 parameters** (< 2 M).

![maxpool](plots/06a_maxpool_maps.png)
*Feature maps before/after MaxPooling2D(2,2).*

![avgpool](plots/06b_avgpool_maps.png)
*Feature maps before/after AveragePooling2D(2,2).*

### 4. Backpropagation in CNN & training (Task A4)
Forward/backward pass explained: dense gradients as in an MLP, conv-weight gradients by correlating the upstream gradient with the input patch, **max-location switch** for MaxPooling, equal split for AveragePooling, reshape for Flatten. Trained with Adam + categorical cross-entropy, `EarlyStopping` and `ReduceLROnPlateau`.

![training curves](plots/07_training_curves.png)
*Training/validation loss and accuracy; the code marks the EarlyStopping epoch (red dashed) and learning-rate reductions (grey dashed); in this short 15-epoch run neither fired for this model, so no lines appear. They show up in longer runs.*

![confusion matrix](plots/08_confusion_matrix.png)
*Confusion matrix on the test set. Most-confused pairs: Cat↔Dog (444), Airplane↔Ship (253), Bird↔Deer (242).*

![misclassified](plots/09_misclassified.png)
*10 misclassified test images with true and predicted labels.*

### 5. Data augmentation (Task A5)
Augmentation acts as a regulariser by showing a different random version of every image each epoch. Implemented with `ImageDataGenerator` and with Keras preprocessing layers (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomTranslation`).

![augmentation](plots/10_augmentation_grid.png)
*One image and 9 random augmentations.*

![aug comparison](plots/11_aug_comparison.png)
*No augmentation vs augmentation (4 lines).*

### 6. Transfer learning & residual connection (Task A6)
**MobileNetV2 (ImageNet)** on images resized to 96×96: *feature extraction* (frozen base, only the head trained: 165,258 of 2,423,242 parameters trainable) and *fine-tuning* (top 30 layers unfrozen, Adam lr = 1e-5). A **residual block** (1×1 shortcut + two 3×3 convs + Add + ReLU) is built with the Functional API to show how skip connections let gradients bypass layers and fix vanishing gradients (ResNet).

![fine-tuning](plots/12_finetune_history.png)
*Feature-extraction and fine-tuning history concatenated; purple dashed line = start of fine-tuning.*

## 📊 Results (reduced `FAST_MODE` run, CPU)

![results table](plots/13_results_table.png)

| Model | Augmentation | Transfer Learning | Test Accuracy | Parameters |
|---|---|---|---|---|
| LeNet-5 | No | No | 46.37 % | 62,006 |
| CNN Scratch (No Aug) | No | No | 59.99 % | 175,018 |
| CNN Scratch + Aug (ImageDataGenerator) | ImageDataGenerator | No | 58.54 % | 175,018 |
| CNN + Keras Aug Layers | Keras layers | No | 50.89 % | 175,018 |
| **MobileNetV2 Feature Extraction** | No | Feature Extraction | **75.58 %** | 2,423,242 |
| MobileNetV2 Fine-Tuned | No | Fine-Tuning | 75.30 % | 2,423,242 |

**Reading the results:** transfer learning gives by far the best accuracy for the least effort. With only 15 epochs on 12,000 images, augmentation did not beat the plain CNN (it needs longer training to pay off), and fine-tuning for 3 epochs matched feature extraction. Run with `FAST_MODE = False` for the full-budget numbers.

## 🛠️ Tools used
Python 3 · TensorFlow 2.x / Keras · NumPy · Pandas · Matplotlib · SciPy (`convolve2d`) · scikit-learn (confusion matrix) · Jupyter Notebook
