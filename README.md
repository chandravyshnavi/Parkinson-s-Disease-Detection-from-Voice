# Parkinson-s-Disease-Detection-from-Voice

    ## Project Overview
    This project investigates machine-learning methods for classifying Parkinson's disease using acoustic features extracted from voice recordings.

    It compares individual acoustic feature families with static equal-weight fusion and consistency-adaptive feature fusion. Evaluation uses participant-grouped cross-validation to reduce participant-level data leakage.

    ## Dataset
    The project uses the Italian Parkinson's Voice and Speech (ItalianPVS) dataset.

    The full dataset is not included in this repository. Refer to `data/DATASET_INFO.md` for dataset information and access instructions.

    ## Repository Structure
    - `code/` – source notebook and supporting code
    - `data/` – dataset information and access instructions
    - `results/` – result tables and figures
    - `paper/` – research paper in editable and PDF formats
    - `slides/` – presentation in PowerPoint and PDF formats

    ## Installation
    Install the required Python libraries:

    ```bash
    pip install -r requirements.txt
    ```

    ## How to Run
    1. Open the notebook in `code/`.
    2. Make sure the dataset is downloaded and placed in the location specified in the notebook.
    3. Run the notebook cells in order.

    ## Main Experimental Results
    On the controlled participant-level evaluation:
    - All-feature model (47 features): 97.5% accuracy.
    - Static equal-weight fusion: 97.5% accuracy.
    - Consistency-adaptive fusion: 95.0% accuracy.
    - Nested learned fusion: 90.0% accuracy.

    These are results from the project's current experiments, not externally validated clinical performance.

    ## Important Note
    This project is for academic research and is not intended to diagnose Parkinson's disease or replace professional medical assessment.
