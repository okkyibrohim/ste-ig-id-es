# Sentiment Phrase Extraction from Indonesian Instagram Posts

## Dataset

The [dataset](dataset/) contains 5,000 Indonesian Instagram posts on environmental topics. Usernames and mentions are masked.

Three annotators marked sentiment phrases in each post as Exp_Positive or Exp_Negative. We measured inter-annotator agreement at the token level with pairwise Cohen's kappa. The κ was 0.292 for annotators 1 and 2, 0.254 for annotators 1 and 3, and 0.422 for annotators 2 and 3, with an average of 0.322. Under [Landis and Koch (1977)](https://pubmed.ncbi.nlm.nih.gov/843571/), the average indicates fair agreement and can be used for the experiment.

The [final labels](dataset/final_aggregated/) were aggregated by token-level majority vote. Tokens where all three annotators disagreed were labeled O. The data was split into 3,200 training, 800 validation, and 1,000 test posts.

| Split | Posts | Exp_Positive | Exp_Negative |
| --- | --- | --- | --- |
| Train | 3,200 | 4,274 | 3,381 |
| Validation | 800 | 1,065 | 809 |
| Test | 1,000 | 1,281 | 1,003 |

## Model Training and Evaluation

We framed the task as token classification with BIO tags and fine-tuned six IndoBERT models (lite-base, base, and large, each in p1 and p2). All models were trained for 25 epochs, and the checkpoint with the best validation F1 was kept.

We evaluated each model on the test set at the phrase level. Strict matching requires the exact phrase and sentiment. Soft matching requires the same sentiment and at least one shared word. All scores below are macro averages over the Exp_Positive and Exp_Negative labels.

### Results of all models (soft matching)

| Model | Recall | Precision | Macro F1 |
| --- | --- | --- | --- |
| indobert-lite-base-p1 | 0.545 | 0.690 | 0.609 |
| indobert-lite-base-p2 | 0.650 | 0.694 | 0.671 |
| indobert-base-p1 | 0.633 | 0.694 | 0.656 |
| indobert-base-p2 | 0.596 | 0.696 | 0.637 |
| indobert-large-p1 | 0.731 | 0.658 | 0.692 |
| **indobert-large-p2** | **0.725** | **0.715** | **0.720** |

### Full evaluation of indobert-large-p2

| Mode | Aggregate | Recall | Precision | F1 |
| --- | --- | --- | --- | --- |
| Soft | Exp_Positive | 0.708 | 0.665 | 0.686 |
| Soft | Exp_Negative | 0.742 | 0.765 | 0.753 |
| Soft | Macro | 0.725 | 0.715 | **0.720** |
| Strict | Exp_Positive | 0.267 | 0.251 | 0.259 |
| Strict | Exp_Negative | 0.292 | 0.301 | 0.297 |
| Strict | Macro | 0.280 | 0.276 | **0.278** |

indobert-large-p2 achieved the best macro F1. Predictions and confusion matrices are in [final_evaluation/](final_evaluation/).

## Development Environment

All experiments ran on Kaggle notebooks with one NVIDIA Tesla T4 GPU with 16 GB of memory, using Python 3.13. The main libraries are listed below, and the full list of pinned versions is in [requirements.txt](requirements.txt).

| Library | Version | Purpose |
| --- | --- | --- |
| Simple Transformers | 0.70.8 | Access and fine-tune the IndoBERT models |
| Transformers | 5.16.1 | Model and tokenizer backend for Simple Transformers |
| PyTorch | 2.11 | Deep learning backend |
| Pandas | 2.3.3 | Data handling in JSON and Excel formats |
| NumPy | 2.1.3 | Matrix and array processing |
| Scikit-learn | 1.6.1 | Per-label and macro evaluation metrics |
| Matplotlib | 3.10.0 | Visualization of evaluation results |

## Citation
The code and the data in this repository can be used for free, but if you want to publish a paper/publication using this code/data, please cite this publication:
**Muhammad Okky Ibrohim, Christofer Octovianto, Indra Budi, Naufal Zafran Fadil, Muhamad Hakim Nizami, and Arya Lesmana. 2026. Extraction of Sentiment Phrases Related to Environmental Sustainability Topics on Indonesian Instagram. (In the review process at [ACM Transactions on Asian and Low-Resource Language Information Processing (ACM TALLIP)](https://dl.acm.org/toc/tallip/justaccepted)).** 
## License
<a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/"><img alt="Creative Commons License" style="border-width:0" src="https://i.creativecommons.org/l/by-nc-sa/4.0/88x31.png" /></a><br />This work is licensed under a <a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/">Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License</a>.
