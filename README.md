# VisionInspect AI

### A Morphology-Guided Probabilistic Framework for Industrial Surface Defect Classification Using Deep Learning

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

VisionInspect AI is an applied mathematics and computer vision research project for automated inspection of magnetic-tile surfaces. It integrates deep learning, binary defect segmentation, digital geometry, statistical inference and Bayesian classification into a unified probabilistic framework.

Rather than relying exclusively on a convolutional neural network to classify defects, the system investigates whether **explicit geometric information extracted from predicted defect masks can complement learned visual representations**.

The final framework combines a partially fine-tuned ResNet18 with a morphology-based Bayesian classifier using validation-optimized convex probability fusion.

| Hybrid test accuracy | U-Net test Dice | Morphology-only accuracy | Test log-loss reduction |
| :---: | :---: | :---: | :---: |
| **94.55%** | **0.7769** | **87.62%** | **~24.3%** |

**Key finding:** The hybrid model reduces multiclass test log loss from **0.2451 to 0.1856** while preserving the appearance model's classification accuracy and all 202 test-set hard-label predictions. The improvement is probabilistic, not an increase in classification accuracy.

## 1. Research motivation

Industrial surface defects differ in size, thickness, spatial extent, shape and texture. Although CNNs learn discriminative appearance representations, conventional image classification does not explicitly quantify these geometric properties.

This project addresses three connected questions:

- Can a segmentation model recover useful defect geometry from previously unseen grayscale images?
- Can statistical modelling of predicted morphology provide meaningful class probabilities despite imperfect segmentation?
- Can these probabilities complement a stronger appearance classifier under a principled fusion objective?

The contribution is the evaluated integration of these techniques, with particular emphasis on measurement reliability, class discriminability and probability quality.

## 2. System architecture

```mermaid
flowchart TD
    X[Grayscale magnetic-tile image] --> R[ResNet18 appearance classifier]
    X --> U[Binary U-Net with ResNet18 encoder]
    R --> A[Appearance probabilities]
    U --> M[Original-resolution predicted mask]
    M --> Z{Foreground present?}
    Z -->|Yes| G[Five geometric descriptors]
    Z -->|No| E[Mask occurrence likelihood]
    G --> B[Regularized Gaussian likelihood and class priors]
    B --> P[Morphology posterior probabilities]
    E --> P
    A --> F[Convex probability fusion]
    P --> F
    F --> C[Final class and six probabilities]
    M --> V[Defect localization and geometry]
```

The two branches process the same input image. The appearance branch captures visual features, whereas the morphology branch estimates defect geometry and converts it into class probabilities. **Ground-truth masks are required for segmentation supervision and evaluation, but not for inference.**

## 3. Dataset

The project uses the Magnetic Tile Surface Defect Dataset, with grayscale images and corresponding defect annotations.

| Class | Images | Train | Validation | Test |
| --- | ---: | ---: | ---: | ---: |
| Blowhole | 115 | 80 | 17 | 18 |
| Break | 85 | 60 | 13 | 12 |
| Crack | 57 | 40 | 8 | 9 |
| Fray | 32 | 22 | 5 | 5 |
| Free (defect-free) | 952 | 666 | 143 | 143 |
| Uneven | 103 | 72 | 16 | 15 |
| **Total** | **1,344** | **940** | **202** | **202** |

- **1,344 original images + 1,344 annotation masks** (2,688 files).
- 392 defective and 952 defect-free images.
- Stratified image-level split, approximately 70/15/15, with random seed 42.
- Defect-free samples account for 70.83% of the dataset. Balanced accuracy, macro F1 and Matthews correlation coefficient (MCC) are therefore reported alongside accuracy.
- Four inconsistent annotations are excluded from segmentation supervision/evaluation, but all images are retained for classification.

The dataset is organized as paired `.jpg` images and `.png` masks with matching filenames:

```text
data/raw/magnetic_tile/
├── MT_Blowhole/Imgs/
├── MT_Break/Imgs/
├── MT_Crack/Imgs/
├── MT_Fray/Imgs/
├── MT_Free/Imgs/
└── MT_Uneven/Imgs/
```

## 4. Methodology

### 4.1 Statistical data characterization

Initial investigations cover image integrity, class imbalance, image dimensions, brightness, RMS contrast, Laplacian-variance sharpness and reference-mask geometry. Statistical comparisons use Shapiro–Wilk, Levene, Kruskal–Wallis and Dunn's post-hoc tests where appropriate.

Global brightness and contrast did not show statistically significant class differences at the 5% level in the exploratory analysis. Sharpness differed among defective classes, particularly for Fray. These findings informed preprocessing and motivated further investigation of localized geometric information.

### 4.2 Appearance-based classification

The visual classification experiments progress from custom CNN baselines through Optuna hyperparameter tuning to transfer learning using ResNet18 and EfficientNet-B0.

The selected model is an ImageNet-pretrained **ResNet18 with layers 3, 4 and the classification head fine-tuned**. It processes 224 × 224 images converted to three grayscale channels and normalized using ImageNet statistics. Softmax produces six class probabilities.

### 4.3 Binary defect segmentation

A U-Net with an ImageNet-pretrained ResNet18 encoder predicts a single foreground probability map. Training uses a combined binary cross-entropy and soft Dice objective:

$$
\mathcal{L}_{seg}=0.5\mathcal{L}_{BCE}+0.5\mathcal{L}_{Dice}
$$

Frozen-encoder and partially fine-tuned configurations are compared using validation Dice. The selected partial fine-tuning checkpoint is epoch 18 of 20, with validation Dice of **0.7912**.

At inference, the sigmoid probability map is interpolated back to the original image dimensions before thresholding at 0.5. This restores the original coordinate grid for pixel-based measurements, although it cannot recover details lost during resizing.

### 4.4 Morphological feature extraction and statistical selection

Twelve descriptors are extracted from reference and predicted masks: area, coverage, perimeter, circularity, aspect ratio, eccentricity, solidity, connected components, skeleton length, mean thickness, maximum thickness and thickness variability.

Measurement reliability is evaluated using paired absolute errors, median absolute relative errors and Spearman rank correlation. Class discriminability is investigated using Kruskal–Wallis tests, Benjamini–Hochberg adjustment and rank-based effect sizes.

On the defective validation samples:

- Seven of twelve descriptors achieve Spearman correlation of at least 0.90 against reference measurements.
- Ten of twelve achieve median absolute relative error below 15% (with feature-specific availability).
- All twelve predicted descriptors show class-associated differences in the exploratory adjusted tests conditional on non-empty predictions.

Five descriptors are retained to balance reliability, class separation and model dimensionality:

| Selected feature | Spearman correlation | Median absolute relative error | Purpose |
| --- | ---: | ---: | --- |
| Coverage | 0.9475 | 11.02% | Relative defect size |
| Mean thickness | 0.9468 | 12.74% | Estimated local width |
| Skeleton length | 0.9184 | 25.86% | Structural extent |
| Circularity | 0.8824 | 8.79% | Boundary compactness |
| Solidity | 0.7741 | 4.28% | Convex-hull occupancy |

Lengths and thicknesses are in pixels, not physical units. Feature selection is exploratory rather than an exhaustive optimal-subset search.

### 4.5 Two-part Bayesian morphology classifier

An empty predicted mask does not necessarily imply a defect-free image. Similarly, non-empty predictions may occur for defect-free images. The classifier explicitly accounts for both cases.

Let $Z$ indicate whether a predicted mask is non-empty, $C_k$ denote a class, $\pi_k$ its training prior, and $\mathbf{u}$ the transformed and standardized geometry vector.

For empty masks:

$$
P_M(C_k\mid Z=0) = \frac{\pi_k P(Z=0\mid C_k)}{\sum_j \pi_j P(Z=0\mid C_j)}
$$

For non-empty masks:

$$
P_M(C_k\mid \mathbf{u},Z=1) = \frac{\pi_k P(Z=1\mid C_k) p(\mathbf{u}\mid C_k,Z=1)}{\sum_j \pi_j P(Z=1\mid C_j) p(\mathbf{u}\mid C_j,Z=1)}
$$

The statistical model uses:

- Empirical training class priors and Laplace-smoothed mask occurrence probabilities.
- Log transformations for coverage, and `log1p` for mean thickness and skeleton length, followed by training-only standardization.
- Class-conditional multivariate Gaussian likelihoods with full covariance matrices.
- Covariance shrinkage, $\widetilde{\Sigma}_k=0.8S_k+0.2I_5$, to ensure positive definiteness and improve numerical stability.
- Log-domain posterior computation using `logsumexp`.

Unlike Gaussian Naive Bayes, this model retains class-specific covariance between geometric features.

### 4.6 Convex probability fusion

The two probability distributions are combined using a linear opinion pool:

$$
P_H=\alpha P_R+(1-\alpha)P_M,\qquad 0\leq\alpha\leq1
$$

The global fusion weight is selected by minimizing validation multiclass log loss over 101 candidates, from 0 to 1 in increments of 0.01. For appearance and morphology probabilities $r_i$ and $m_i$ assigned to the true class of observation $i$:

$$
\mathcal{L}(\alpha)=-\frac{1}{N}\sum_{i=1}^N\log\left[m_i+\alpha(r_i-m_i)\right]
$$

On the finite positive-probability domain, the second derivative is nonnegative, establishing convexity of the mathematical objective. The implementation uses grid search rather than a derivative-based solver.

The selected grid optimum is **$\alpha=0.92$**, giving validation log loss of **0.1438**:

$$
\boxed{P_H=0.92P_R+0.08P_M}
$$

The test set is not used to optimize the fusion weight. This is a convex probability mixture, not an assumption of independence between the branches or an exact joint Bayesian posterior.

<!-- Optional: after confirming the figure is committed, embed outputs/figures/hybrid_fusion_optimization.png here. -->

## 5. Experimental results

### Final classification performance (202 test images)

| Metric | ResNet18 | Morphology-based Bayesian | Hybrid |
| --- | ---: | ---: | ---: |
| Accuracy | **94.55%** | 87.62% | **94.55%** |
| Balanced accuracy | **0.8740** | 0.6446 | **0.8740** |
| Macro F1 | **0.8856** | 0.6118 | **0.8856** |
| MCC | **0.8852** | 0.7411 | **0.8852** |
| Multiclass log loss ↓ | 0.2451 | 0.3739 | **0.1856** |

The morphology branch correctly classifies 177 of 202 images. The ResNet18 and hybrid classifiers both correctly classify 191 of 202 images. Although the geometry-only branch is weaker, its probability estimates complement the appearance branch: the relative test log-loss reduction is approximately **24.3%**.

The hybrid changes no hard-label predictions in this test set. Lower log loss indicates a better observed probabilistic score; it does not independently establish improved calibration or statistical significance.

<!-- Optional: after confirming the figure is committed, embed outputs/figures/final_hybrid_model_comparison.png here. -->

### Class-wise test F1

| Class | ResNet18 | Morphology | Hybrid |
| --- | ---: | ---: | ---: |
| Blowhole | 0.9730 | 0.7805 | 0.9730 |
| Break | 0.6667 | 0.3333 | 0.6667 |
| Crack | 0.9412 | 0.7000 | 0.9412 |
| Fray | 0.8000 | 0.0000 | 0.8000 |
| Free | 0.9653 | 0.9477 | 0.9653 |
| Uneven | 0.9677 | 0.9091 | 0.9677 |

Break and Fray remain challenging, particularly for the geometry-only classifier. Aggregate accuracy must be interpreted alongside minority-class performance.

### Original-resolution segmentation performance

| Metric | Selected U-Net |
| --- | ---: |
| Dice | 0.7769 |
| Intersection over Union (IoU) | 0.6859 |
| Pixel precision | 0.8112 |
| Pixel recall | 0.7915 |
| False-positive mask rate | 13.99% |

Segmentation is evaluated on 200 valid test annotations: 57 defective and 143 defect-free. Dice, IoU, precision and recall are averaged over the defective images. The false-positive mask rate is the proportion of defect-free images with any predicted foreground (20/143).

<!-- Optional: after confirming the figure is committed, embed outputs/figures/unet_classwise_mask_comparison.png here. -->

## 6. Repository organization

The following describes the notebook-oriented project layout and expected artifact locations. Large datasets and checkpoints may need to be obtained separately.

```text
VisionInspect-AI/
├── data/
│   ├── raw/magnetic_tile/              # Original image-mask pairs
│   └── processed/                     # Split manifest and geometric features
├── notebooks/
│   ├── 01_dataset_understanding.ipynb
│   ├── 02.Statistical_Analysis_of_Original_Grayscale_Images.ipynb
│   ├── 03.defect_mask_analysis.ipynb
│   ├── 04.image_data_cleaning.ipynb
│   ├── 05.baseline_CNN.ipynb
│   ├── 06.hyperparameter_tuning.ipynb
│   ├── 07.ResNet.ipynb
│   ├── 08.EfficientNet.ipynb
│   ├── 09.error_analysis.ipynb
│   ├── 11.Unet_segmentation.ipynb
│   └── 13.Morphology_Guided_Hybrid_Classification.ipynb
├── src/utils/                         # Shared statistical utilities
├── outputs/
│   ├── models/                        # Model checkpoints and Bayesian configuration
│   ├── metrics/                       # Experimental CSVs
│   └── figures/                       # Research visualizations
└── README.md
```

The separate morphology extraction and reliability stage between segmentation and hybrid classification is represented by the processed feature dataset and exported statistics. Include its source notebook when publishing the complete reproducible workflow. Notebook numbering follows the existing project files; gaps are intentional in this listing.

## 7. Getting started

### Dependencies

Create a virtual environment from the repository root:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Install a PyTorch and torchvision build appropriate to your CPU/CUDA environment, following the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/). Then install the remaining notebook dependencies:

```bash
python -m pip install jupyterlab numpy pandas scipy scikit-learn scikit-image scikit-posthocs matplotlib seaborn pillow opencv-python optuna torchsummary segmentation-models-pytorch joblib
jupyter lab
```

These are the principal dependencies, not a tested, version-pinned environment lockfile. A CUDA-enabled GPU is recommended for training.

### Reproduce the workflow

1. Place the paired magnetic-tile dataset in `data/raw/magnetic_tile/` using the class folders listed above.
2. Launch the notebooks with their working directory set to `notebooks/`, as several use `Path.cwd().parent` to locate the project root. Ensure the shared `src/utils/statistical_analysis.py` module is available.
3. Run notebooks 01–09 for data investigation, CNN development, transfer learning and error analysis.
4. Run notebook 11 to train and select the segmentation model. Preserve `data/processed/dataset_split.csv` to maintain consistent partition membership.
5. Generate the predicted-mask geometric features using the morphology extraction stage, or restore the existing `data/processed/morphological_features.csv` (1,344 rows × 34 columns).
6. Run notebook 13 to fit the Bayesian classifier, optimize the fusion weight on validation data, evaluate the test set and serialize the final configuration.

The final hybrid notebook expects `outputs/models/resnet18_partial3_4_full.pth`. Notebook 07 originally saves this file in its working directory; place it at the expected location before running notebook 13.

### Key model artifacts

| File (expected under `outputs/models/`) | Purpose |
| --- | --- |
| `resnet18_partial3_4_full.pth` | Trained appearance classifier |
| `best_unet_partial.pth` | Selected U-Net state dictionary |
| `final_unet_model.pth` | Serialized segmentation model |
| `morphology_preprocessing.pkl` | Fitted geometry standardization parameters |
| `hybrid_classifier.pkl` | Class priors, mask occurrence probabilities, Gaussian parameters and fusion weight |

The hybrid configuration stores the fitted statistical parameters; it does not itself contain the feature extraction or inference functions. Reuse the notebook implementations for inference parity. Load serialized Python/PyTorch objects only from trusted sources.

### Experimental records

Key result files include `final_hybrid_model_comparison.csv`, `final_classwise_comparison.csv`, `hybrid_fusion_optimization.csv`, `morphology_classifier_validation.csv`, `classwise_morphological_reliability.csv`, `unet_model_comparison.csv` and `unet_final_test_results.csv`.

## 8. Technology stack

| Area | Tools |
| --- | --- |
| Deep learning | PyTorch, torchvision, segmentation-models-pytorch |
| Image processing and digital geometry | OpenCV, Pillow, scikit-image |
| Statistical and numerical modelling | NumPy, SciPy, pandas, scikit-learn, scikit-posthocs |
| Hyperparameter optimization | Optuna |
| Visualization | Matplotlib, Seaborn |
| Experimentation and serialization | Jupyter, joblib, PyTorch checkpoints |

## 9. Limitations and future scope

- Evaluation is restricted to a single magnetic-tile dataset with substantial class imbalance. The image-level split does not establish specimen-level independence, and the test set was previously inspected during appearance-model development.
- The morphology classifier uses some in-sample U-Net predictions for training. Out-of-fold segmentation features and independent external validation would provide a stronger assessment.
- Geometry is affected by segmentation errors, image resolution and acquisition scale. Physical measurement calibration has not been established.
- Gaussian likelihoods, heuristic feature selection and a global fusion weight are modelling choices; generalization to new production environments remains unverified.
- Results are from the reported experimental run. Multi-seed uncertainty analysis, paired significance tests and probability-calibration evaluation remain future work.

The framework is a research prototype, not a certified production quality-control system or a validated pass/fail decision engine.

## 10. Project status

Core research, model development, statistical analysis and comparative evaluation are completed. A Streamlit inference interface is planned to expose image classification, the predicted defect mask, geometric measurements and branch-level probabilities. Application release and end-to-end inference packaging are not represented as completed in this repository description.

## Author

**Pradhuman Kumar Soni**

Mathematics and Scientific Computing · Statistical modelling · Deep learning · Computer vision

MSc dissertation research project — National Institute of Technology Warangal.

---

If you use this work, acknowledge the project and the original Magnetic Tile Surface Defect Dataset authors. Confirm the original dataset distribution, citation and license before redistributing any images or masks. Repository licensing should be specified by the author before publication.
