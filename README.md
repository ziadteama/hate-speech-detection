# Hate Speech Detection

Classifies tweets as **hate speech**, **offensive language**, or **neither**, using a stacked ensemble
built without any pretrained language model. On hate speech it slightly beats published BERT-based results.

## Data
Davidson et al. (2017), *Automated Hate Speech Detection and the Problem of Offensive Language*:
24,783 tweets labelled by crowd workers ([source](https://github.com/t-davidson/hate-speech-and-offensive-language)).
It's heavily imbalanced: 1,430 hate (5.8%), 19,190 offensive (77.4%), 4,163 neither (16.8%).
The headline metric is **macro F1**, which weights the rare hate class equally with the others.

All models use the same stratified 80/20 train/test split (`random_state=42`, 4,957 test tweets).
The test set is used once, at the end; all tuning uses cross-validation on the training set.

## Cleaning
Lowercase, URLs → `URL`, @mentions → `USER`, strip `RT`, HTML-encoded emojis and stray symbols.

## Final model: stacked ensemble
1. **Four base models**, each producing hate/offensive/neither probabilities:
   * TF-IDF (word 1–3 grams + char 2–5 grams) → logistic regression (class-balanced)
   * Same features → calibrated linear SVM
   * NB-SVM (naive-Bayes log-count ratios → logistic regression)
   * Neural net trained from scratch: BiGRU over words + char-CNN, averaged over 3 seeds
2. **Stacker:** a logistic regression learns how to combine the four, trained on 5-fold
   out-of-fold predictions so it never sees a model's predictions on its own training data.
3. **Tuned decision thresholds:** per-class offsets chosen on out-of-fold data to maximise macro F1.
   This is the main gain: it makes the model flag hate speech more readily (hate recall 0.34 → 0.52).

## Results (test set, 4,957 tweets)
| Model | Macro F1 | Hate F1 | Weighted F1 | Accuracy |
|---|---|---|---|---|
| TF-IDF + logistic regression | 0.735 | 0.413 | 0.889 | 88.5% |
| Calibrated linear SVM | 0.709 | 0.322 | 0.894 | 90.5% |
| NB-SVM | 0.724 | 0.375 | 0.891 | 89.5% |
| BiGRU + char-CNN (3 seeds) | 0.759 | 0.451 | 0.904 | 90.2% |
| Simple average of the four | 0.748 | 0.421 | 0.902 | 90.5% |
| Stacked | 0.723 | 0.337 | 0.901 | 91.1% |
| **Stacked + tuned thresholds (final)** | **0.764** | **0.463** | **0.904** | 90.0% |

Final model per class: hate P 0.42 / R 0.52 / F1 0.46 · offensive F1 0.94 · neither F1 0.89.

**Two-class view** (hate + offensive merged into "abusive", as some papers do): 96.1% accuracy, abusive F1 0.976.

## Comparison with published work
| Work | Model | Result on Davidson |
|---|---|---|
| Davidson et al. 2017 | Logistic regression | weighted F1 0.90 |
| Mozafari et al. 2019 ([arXiv](https://arxiv.org/abs/1910.12574)) | BERT + CNN | weighted F1 0.92 |
| Malik et al. 2022 ([arXiv](https://arxiv.org/abs/2202.09517)) | BERT + CNN / ELECTRA | macro F1 0.76, weighted 0.91 |
| BERT ensembles 2022 ([arXiv](https://arxiv.org/abs/2209.06505)) | soft-voting BERT ensemble | macro F1 0.760, acc 90.5% |
| Computación y Sistemas 2024 ([link](https://www.scielo.org.mx/scielo.php?script=sci_arttext&pid=S1405-55462024000301031&lng=en&nrm=iso&tlng=en)) | stacked transformers | acc 92.5%, F1 0.918 |
| ACMSE 2025 ([arXiv](https://arxiv.org/abs/2509.14266)) | RoBERTa, **2-class** | acc 96.5%, F1 0.979 |
| **This project** | stacked ensemble, no pretraining | **macro F1 0.764**, weighted 0.904, acc 90.0%; 2-class acc 96.1% |

So the ensemble edges past published BERT models on macro F1 (the hate-speech-sensitive metric)
but trails transformer models by ~1–2 points on weighted F1 / accuracy. Papers use different random
splits, so differences of about ±0.01 are within noise.

## Where to go next
* **Add a pretrained transformer as a fifth base model.** That needs a GPU and access to Hugging Face
  (both unavailable here). In Colab: fine-tune `cardiffnlp/twitter-roberta-base` (3 epochs, lr 2e-5,
  max_length 64) on each of the 5 folds, and feed its out-of-fold probabilities into the stacker.
  It's very likely to push macro F1 toward 0.78–0.80.
* Report the mean over several random splits rather than a single split.

## Files
* `train_baseline.py`: TF-IDF + logistic regression baseline
* `train_neural.py`: BiGRU + char-CNN, with early-stopping experiment
* `train_ensemble.py`: full ensemble experiment, prints every row of the results table (`results_ensemble_log.txt`)
* `build_final_model.py`: rebuilds the final ensemble and saves it to `final_model/`
* `predict.py`: classify your own text with the final model
* `data/labeled_data.csv`: the dataset

## Run it
```bash
pip install -r requirements.txt
python train_ensemble.py        # ~35 min on 2 CPU cores, reproduces the table
python build_final_model.py     # ~35 min, saves final_model/
python predict.py "your text here"
```

## Caveats
* Hate speech recall is only about 52%, and precision 42%: the model still confuses slurs used casually
  with targeted hate, and misses hate without slurs. Annotator disagreement on this class is high, too.
  Example: "shut up you stupid idiot" is flagged as hate (0.76), while "they are vermin, wipe them out"
  is only just flagged (0.52). The model has learned words, not targets.
* Trained on 2017 US tweets: it will miss newer slang, other dialects and other languages, and models on
  this data are known to over-flag African-American English as offensive.
* Use as a research prototype, not for moderation decisions on its own.
