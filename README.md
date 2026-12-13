# TruthSeeker: Comparative Fake News Detection

PROJ-613 capstone | Artificial Intelligence and Data Analytics | Saskatchewan Polytechnic | December 2026

Team: Harsh Patel, Jap Patel and Yasar Shaikh.

## Project overview
We compare classical machine learning (Logistic Regression and linear SVM), deep learning (BERT, CNN, Bi-LSTM and stacking), and Qwen2.5-1.5B-Instruct QLoRA fine-tuning for predicting statement-associated truth labels from tweets. This is a research prototype, not an independent fact-checking service.

## Dataset
Obtain TruthSeeker2023 from the Canadian Institute for Cybersecurity, University of New Brunswick: https://www.unb.ca/cic/datasets/truthseeker-2023.html. Use the original feature CSV `Features_For_Traditional_ML_Techniques_1.csv` (134,198 rows, 64 columns). Follow the provider's usage terms. The dataset is not bundled. The supplied dataset archive contains `Features_For_Traditional_ML_Techniques.csv` (without `_1`); select that file or rename it to match the notebook instructions. Important fields include `tweet`, `statement` and `BinaryNumTarget` (1 = Real, 0 = Fake).

## Running the code
1. Download this repository and the dataset. Open the experiment notebooks in Google Colab using File > Upload notebook.
2. Select Runtime > Change runtime type > GPU (T4 recommended for QLoRA and deep learning).
3. For classical ML, use the file-specific setup described below. Execute the setup cells and upload the original CSV when prompted. Use the installation commands and settings in each notebook rather than assuming identical dependencies across experiments.
4. Run cells in order. For the text-versus-metadata QLoRA notebook, use `RUN_MODE = 'demo'` for a smoke test or `extended` for the full configured run. Preserve test identifiers, manifests, predictions and metrics; export the outputs before closing Colab.
5. Do not include label-derived fields in input features. Keep statements grouped when assessing generalization to unseen claims.

## File inventory
- `notebooks/truthseeker_bert_distilbert_colab.ipynb`: transformer pilot.
- `notebooks/TruthSeeker_BERT_CNN_BiLSTM_Ensemble_Colab.ipynb`: use full / tweet_stratified for historical results; statement_grouped for a stricter new run.
- `notebooks/TruthSeeker_Generative_LLM_QLoRA_FIXED_Colab.ipynb`: Qwen before/after fine-tuning; use extended mode for the reported run.
- `notebooks/TruthSeeker_Text_vs_Metadata_QLoRA_Colab.ipynb`: matched metadata comparison, extended mode.
- `results/`: aggregate metrics and experiment settings extracted from supplied results archives.
- `notebooks/classical_ml_pipeline_executed.ipynb`: classical models, feature ablation and explainability. Run this first. Install numpy, pandas, scipy, scikit-learn, matplotlib, seaborn and shap if needed. Upload the feature CSV to the working directory and set BOTH DATA_PATH assignments to its actual filename (the historical second assignment omits `_1`). The notebook exports `classical_combined_preds_on_shared_subset.csv`; supply it to the transformer pilot when prompted for the agreement analysis.
- Dataset, raw tweet predictions and adapter weights are not included in this public-repository package. Keep those separately and follow dataset usage terms.

The notebooks are source copies with saved outputs omitted where applicable. They have not been independently rerun for packaging. Historical feature choices and split limitations are retained; do not interpret the absence of a single-feature correlation as proof of no leakage.

## Reported results
| Experiment | Accuracy | Evaluation |
| --- | ---: | --- |
| Combined text + metadata SVM | 98.55% | Random tweet-level split |
| Stacked deep learning ensemble | 99.09% | Random tweet-level split |
| Qwen before fine-tuning | 48.00% | Statement-grouped test |
| Qwen after fine-tuning (5,000 training examples) | 78.00% | Same statement-grouped test |
| Qwen text only | 79.67% | Matched grouped test (300 examples) |
| Qwen text + metadata | 76.33% | Same matched grouped test |

921 underlying statements overlapped across the original training and test partitions. The tweet-level results are therefore not directly comparable with the grouped Qwen results. Qwen macro F1 improved from 0.4443 to 0.7704. The subsequently supplied matched metadata experiment used 5,000 training examples per arm and 300 shared test examples. Macro F1 was 0.7947 for text only and 0.7626 for text + metadata; accuracy decreased by 3.33 percentage points. This is a finding for this configuration, not a universal conclusion.

## Acknowledgments
TruthSeeker2023 dataset creators, Olagunju and Awoyelu (2024), project supervisor Dr. Abu Hena Al Muktadir, and open-source Python/ML communities. ChatGPT assisted with code explanation, troubleshooting and documentation.
