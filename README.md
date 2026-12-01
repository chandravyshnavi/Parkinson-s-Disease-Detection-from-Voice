# Parkinson’s Disease Detection from Voice Using Machine Learning

## 1. Project Overview

Parkinson’s disease (PD) is a progressive neurological disorder that can affect speech production and voice characteristics. Changes in pitch, vocal stability, phonation, and spectral properties can provide useful acoustic information for studying Parkinson’s disease.

This project develops and evaluates a machine-learning framework for **subject-independent Parkinson’s disease classification using acoustic features extracted from voice recordings**.

The project investigates multiple acoustic feature families, individual classification models, and feature-fusion strategies. Particular attention is given to participant-level data leakage, recording variability, and the potential usefulness of consistency-based adaptive feature fusion.

The experiments use the Italian Parkinson’s Voice and Speech (ItalianPVS) dataset.

## 2. Project Objectives

The main objectives are:

- To extract meaningful acoustic features from sustained-vowel voice recordings.
- To investigate different acoustic feature families for Parkinson’s disease classification.
- To compare individual feature-family models with combined-feature models.
- To implement static equal-weight and consistency-adaptive feature-fusion approaches.
- To evaluate model performance using participant-grouped cross-validation.
- To reduce participant-level data leakage by ensuring that recordings belonging to the same participant are not divided between training and testing folds.
- To analyse the effect of restricting the experiment to recordings originally sampled at 16 kHz.

## 3. Dataset Description

### Dataset Name

**Italian Parkinson’s Voice and Speech (ItalianPVS) Dataset**

The original dataset archive contains three participant groups:

| Participant Group              | Participants | Recordings |
| ------------------------------ | -----------: | ---------: |
| Parkinson’s disease (PD)       |           28 |        437 |
| Elderly healthy controls (EHC) |           22 |        349 |
| Young healthy controls (YHC)   |           15 |         45 |
| **Total**                      |       **65** |    **831** |

### Experimental Cohorts

The main binary classification experiment uses sustained-vowel recordings from Parkinson’s disease participants and elderly healthy controls.

**Primary vowel cohort**

- 250 recordings
- 50 provisional participants
- 28 PD participants
- 22 EHC participants
- 140 PD recordings and 110 EHC recordings
- Five vowel recordings per participant

**Controlled original-16-kHz cohort**

- 200 recordings
- 40 participants
- 18 PD participants
- 22 EHC participants
- 90 PD recordings and 110 EHC recordings
- Five recordings per participant
- All recordings were originally sampled at 16 kHz

The controlled cohort was created to reduce variation in original sampling rates. Resampling recordings to a common rate does not necessarily remove all acquisition or recording differences.

### Dataset Access

The complete dataset is not included in this repository because of its size.

Refer to `data/DATASET_INFO.md` for dataset access information, source details, and any required download instructions.

Users must follow the dataset provider’s access conditions and citation requirements.

## 4. Methodology

The proposed framework consists of audio preprocessing, acoustic feature extraction, participant-level aggregation, machine-learning classification, and feature-fusion evaluation.

### 4.1 Audio Preprocessing

The voice recordings are prepared before feature extraction.

The preprocessing workflow includes:

- Loading the audio recordings.
- Inspecting audio properties and sampling rates.
- Standardising recordings to a 16 kHz sampling rate for feature extraction.
- Preparing sustained-vowel recordings for acoustic analysis.
- Extracting numerical acoustic measurements from each recording.

The primary cohort includes recordings originally sampled at both 16 kHz and 44.1 kHz. Therefore, resampling is treated as sampling-rate standardisation rather than proof that all acquisition differences have been eliminated.

### 4.2 Acoustic Feature Extraction

A total of **47 features** are extracted from each recording.

These features are organised into four groups:

| Feature Family             | Number of Features | Description                                                               |
| -------------------------- | -----------------: | ------------------------------------------------------------------------- |
| Perturbation and phonation |                  6 | Voice stability and phonation-related characteristics                     |
| Spectral                   |                 10 | Frequency-domain characteristics of the voice                             |
| Cepstral                   |                 26 | MFCC-based representations                                                |
| Auxiliary                  |                  5 | Recording duration, amplitude, clipping, and silence-related measurements |
| **Total**                  |             **47** |                                                                           |

**Perturbation and phonation features (6)**

- Voiced frame ratio
- Mean fundamental frequency (F0)
- Standard deviation of F0
- Jitter
- Shimmer
- Harmonics-to-noise ratio (HNR)

**Spectral features (10)**

Mean and standard deviation measurements of:

- Spectral centroid
- Spectral bandwidth
- Spectral rolloff
- Spectral flatness
- Zero-crossing rate

**Cepstral features (26)**

- Mean of 13 Mel-frequency cepstral coefficients (MFCCs)
- Standard deviation of 13 MFCCs

**Auxiliary features (5)**

- Recording duration
- Root mean square (RMS) amplitude
- Peak amplitude
- Clipping ratio
- Silence frame ratio

### 4.3 Participant-Level Feature Aggregation

Each participant contributes five sustained-vowel recordings.

To obtain participant-level representations, the extracted features are aggregated using the median across the five recordings.

This produces one feature vector per participant and reduces the risk of treating multiple recordings from the same person as independent participants.

### 4.4 Machine-Learning Classification

Logistic Regression is used as the primary classification algorithm.

The classification pipeline includes:

1. Feature standardisation using StandardScaler.
2. Logistic Regression classification.
3. Balanced class weighting.
4. Binary classification of Parkinson’s disease and elderly healthy controls.

The principal model configuration includes:

- Regularisation parameter: C = 1.0
- Class weight: balanced
- Maximum iterations: 1000
- Classification threshold: 0.5

### 4.5 Cross-Validation Strategy

The experiments use **StratifiedGroupKFold with five folds**.

This evaluation strategy is important because multiple recordings are associated with each participant.

Participant groups are kept separate between training and testing folds to reduce participant-level data leakage.

The cross-validation configuration uses shuffling with random state 42.

### 4.6 Feature-Fusion Strategies

The project compares three feature-fusion approaches:

**A. Static Equal-Weight Fusion**

The predictions from the perturbation, spectral, and cepstral feature-family models are combined using equal weights.

**B. Consistency-Adaptive Feature Fusion**

This approach assigns adaptive weights to feature-family predictions based on the consistency of feature representations across repeated recordings from a participant.

Within-participant feature dispersion is estimated using a normalised median absolute deviation (MAD) measure.

The approach investigates whether feature families with greater consistency can be assigned greater importance during fusion.

This is a consistency-based approach and should not be interpreted as a validated recording-quality measurement.

**C. Nested Learned Fusion**

A nested grouped cross-validation procedure is used to evaluate a learned fusion approach while separating outer evaluation folds from inner meta-model training.

The fusion experiments focus on the perturbation, spectral, and cepstral feature families. The separate 47-feature baseline also includes auxiliary features.

## 5. Experimental Setup

The project uses Python-based audio processing and machine-learning libraries.

The principal tools and libraries include:

- Python
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Librosa
- Praat Parselmouth
- SoundFile
- Matplotlib
- Seaborn
- Jupyter Notebook

### Evaluation Metrics

The classification models are evaluated using:

- Accuracy
- Balanced Accuracy
- Precision
- Sensitivity (Recall)
- Specificity
- F1-score
- ROC-AUC

Participant-grouped cross-validation is used to estimate subject-independent classification performance within the available dataset.

## 6. Experimental Results

The following results are from the project's current participant-level experiments.

### 6.1 Individual Feature-Family Results

| Feature Model   | Accuracy | Balanced Accuracy | ROC-AUC |
| --------------- | -------: | ----------------: | ------: |
| Perturbation    |   75.00% |            76.26% |  85.61% |
| Spectral        |   77.50% |            77.02% |  92.93% |
| Cepstral        |   87.50% |            87.12% |  92.17% |
| Auxiliary       |   87.50% |            88.64% |  93.69% |
| All 47 Features |   97.50% |            97.22% |  99.75% |

### 6.2 Fusion Comparison

| Fusion Method               | Accuracy | Balanced Accuracy | ROC-AUC |
| --------------------------- | -------: | ----------------: | ------: |
| Static Equal-Weight Fusion  |   97.50% |            97.22% |  96.21% |
| Consistency-Adaptive Fusion |   95.00% |            94.95% |  96.21% |
| Nested Learned Fusion       |   90.00% |            89.90% |  95.45% |

### 6.3 Key Observations

- The all-feature model achieved 97.50% accuracy in the reported participant-level experiment.
- Cepstral and auxiliary feature models performed better than the perturbation and spectral models individually.
- Static equal-weight fusion achieved 97.50% accuracy.
- Consistency-adaptive fusion achieved 95.00% accuracy.
- Nested learned fusion achieved 90.00% accuracy.
- Consistency-adaptive fusion did not outperform static equal-weight fusion in the reported experiment.

These results are dataset-specific experimental findings and should not be interpreted as evidence of clinical diagnostic accuracy or external generalisation.

## 7. Repository Structure

The repository is organised as follows:

```text
Parkinsons-Voice-Detection/
│
├── README.md
├── PROJECT_INFO.docx
├── requirements.txt
├── .gitignore
│
├── code/
│   └── ML_Project(Italian_PVS).ipynb
│
├── data/
│   └── DATASET_INFO.md
│
├── results/
│   ├── nested_fusion_comparison.csv
│   ├── participant_level_voice_features.csv
│   ├── primary_voice_features.csv
│   ├── controlled_16k_voice_features.csv
│   ├── controlled_cohort_with_cv_groups.csv
│   └── figures/
│
├── paper/
│   ├── research_paper.docx
│   └── research_paper.pdf
│
└── slides/
    ├── presentation.pptx
    └── presentation.pdf
```

## 8. Installation and Requirements

### Prerequisites

- Python 3.9 or a compatible Python version
- Jupyter Notebook or JupyterLab
- Git (optional, for cloning the repository)

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Parkinsons-Voice-Detection.git
```

### Step 2: Navigate to the Project Folder

```bash
cd Parkinsons-Voice-Detection
```

### Step 3: Create a Virtual Environment (Recommended)

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

Linux/macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

## 9. How to Run the Project

1. Download or obtain access to the ItalianPVS dataset according to its access conditions.
2. Extract or place the dataset in the directory expected by the notebook.
3. Open the project directory.
4. Launch Jupyter Notebook:

```bash
jupyter notebook
```

5. Navigate to the `code/` directory.
6. Open `ML_Project(Italian_PVS).ipynb`.
7. Verify that the dataset paths in the notebook point to the correct local dataset location.
8. Run the notebook cells sequentially.

The notebook performs the audio-processing, feature-extraction, participant-level aggregation, model-training, cross-validation, fusion-comparison, and result-generation steps implemented in the project.

**Note:** The dataset is not automatically downloaded by this repository. The local dataset paths must be configured before running the notebook. Some output files may be regenerated when the notebook is executed.

##

##

##

##
