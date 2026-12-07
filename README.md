# Hate Speech Detection

Detects **abusive tweets** (hate speech or offensive language) versus **clean** ones, using a stacked
ensemble built without any pretrained language model. It reaches **96.2% accuracy** and **0.977 F1**,
level with published traditional-ML results and within ~0.3 points of RoBERTa.

A finer three-class model (hate / offensive / neither) is included too, see [below](#three-class-model).

## Quick start
```bash
pip install -r requirements.txt
python predict.py "have a great weekend everyone" "shut up you stupid idiot"
#    CLEAN  [abusive 0.15, threshold 0.54]  <- have a great weekend everyone
#  ABUSIVE  [abusive 0.84, threshold 0.54]  <- shut up you stupid idiot

python predict.py --three-class "your text here"     # hate / offensive / neither
```

## Data
Davidson et al. (2017), *Automated Hate Speech Detection and the Problem of Offensive Language*:
24,783 tweets labelled by crowd workers ([source](https://github.com/t-davidson/hate-speech-and-offensive-language)).
Original labels: 1,430 hate, 19,190 offensive, 4,163 neither. For the main task, hate + offensive are merged
into **abusive** (20,620, 83.2%) vs **clean** (4,163, 16.8%), as in recent benchmark papers.

All models share one stratified 80/20 train/test split (`random_state=42`, 4,957 test tweets).
The test set is used once, at the end. All tuning uses 5-fold cross-validation on the training set.

## Method
1. **Cleaning:** lowercase, URLs → `URL`, @mentions → `USER`, strip `RT`, HTML-encoded emojis and stray symbols.
2. **Four base models:**
   * TF-IDF (word 1–3 grams + char 2–5 grams) → logistic regression (class-balanced)
   * Same features → calibrated linear SVM
   * NB-SVM (naive-Bayes log-count ratios → logistic regression)
   * Neural net trained from scratch: BiGRU over words + char-CNN, averaged over 3 seeds
3. **Stacker:** logistic regression trained on the base models' 5-fold out-of-fold predictions.
4. **Decision threshold** tuned on out-of-fold data (0.54).

## Results: two classes (main)
Test set, 4,957 tweets:

| Model | Accuracy | F1 (abusive) | Macro F1 | ROC AUC |
|---|---|---|---|---|
| TF-IDF + logistic regression | 95.36% | 0.9717 | 0.9219 | 0.9844 |
| Calibrated linear SVM | 95.54% | 0.9732 | 0.9205 | 0.9843 |
| NB-SVM | 95.62% | 0.9736 | 0.9226 | 0.9849 |
| BiGRU + char-CNN (3 seeds) | 95.76% | 0.9743 | 0.9274 | 0.9864 |
| **Stacked ensemble (final)** | **96.15%** | **0.9767** | **0.9327** | **0.9879** |

Final model per class: abusive P 0.983 / R 0.971 · clean P 0.863 / R 0.916.
Errors: 70 clean tweets flagged as abusive, 121 abusive tweets missed.

### Comparison with published work (two classes)
| Work | Model | Accuracy | F1 |
|---|---|---|---|
| ACMSE 2025 ([arXiv](https://arxiv.org/abs/2509.14266)) | RoBERTa | 96.49% | 0.9788 |
| ACMSE 2025 | BERT | 96.47% | 0.9787 |
| ACMSE 2025 | CatBoost (best traditional ML) | 96.11% | 0.9762 |
| ACMSE 2025 | HAN + GloVe (best deep learning) | 94.90% | 0.9692 |
| **This project** | stacked ensemble, no pretraining | **96.15%** | **0.9767** |

Our model beats the paper's best traditional and deep learning models, and is ~0.3 points behind
BERT/RoBERTa while being far smaller and training on two CPU cores. The papers use their own random
splits, so differences of a few tenths of a point are within noise.

## Three-class model
The same recipe trained on the original labels (`train_ensemble.py`, saved in `final_model/`), with
per-class decision offsets tuned for macro F1:

| Model | Macro F1 | Hate F1 | Weighted F1 | Accuracy |
|---|---|---|---|---|
| TF-IDF + logistic regression | 0.735 | 0.413 | 0.889 | 88.5% |
| BiGRU + char-CNN (3 seeds) | 0.759 | 0.451 | 0.904 | 90.2% |
| **Stacked + tuned thresholds** | **0.764** | **0.463** | **0.904** | 90.0% |
| Published BERT/ELECTRA ([1](https://arxiv.org/abs/2202.09517), [2](https://arxiv.org/abs/2209.06505)) | ~0.76 | – | ~0.91 | ~90.5% |
| Stacked transformers ([2024](https://www.scielo.org.mx/scielo.php?script=sci_arttext&pid=S1405-55462024000301031&lng=en&nrm=iso&tlng=en)) | – | – | 0.918 | 92.5% |

It slightly beats published BERT models on macro F1, but separating hate speech from plain offensive
language stays hard for every model (hate F1 below 0.5).

## Files
| File | Purpose |
|---|---|
| `predict.py` | classify your own text (2-class default, `--three-class` option) |
| `train_binary.py` | trains + evaluates + saves the 2-class model → `final_model_binary/`, `results_binary.json` |
| `train_ensemble.py` | 3-class ensemble experiment → `results_ensemble.json` |
| `build_final_model.py` | rebuilds and saves the 3-class model → `final_model/` |
| `train_baseline.py`, `train_neural.py` | individual baseline and neural models |
| `results_*_log.txt` | full console output of the training runs |
| `data/labeled_data.csv` | the dataset |

Each training script takes ~30–35 minutes on 2 CPU cores.

## Limitations
* The model mostly learns **words**, not intent or targets. "Shut up you stupid idiot" is flagged as abusive,
  while "all of those people should be wiped out, they are vermin" scores 0.52 and is just missed (threshold 0.54).
  Hateful text without slurs or swearing is its main blind spot.
* The two-class task is easier than it looks: 83% of tweets are abusive, so always guessing "abusive" already
  scores 83%. Report the three-class results alongside it when the hate/offensive distinction matters.
* Trained on 2017 US tweets: it will miss newer slang, other dialects and other languages, and models on this
  data are known to over-flag African-American English as offensive.
* A research prototype, not a moderation system to use on its own.

## Next step
Add a fine-tuned transformer (e.g. `cardiffnlp/twitter-roberta-base`) as a fifth base model in the stacker.
It needs a GPU (Colab is enough) and is the most likely way to pass RoBERTa's 96.5%.
