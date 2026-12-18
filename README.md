# Sentiment Phrase Extraction from Indonesian Instagram Posts

## Dataset

The [dataset](dataset/) contains 5,000 Indonesian Instagram posts on environmental topics. Usernames and mentions are masked.

Three annotators marked sentiment phrases in each post as Exp_Positive or Exp_Negative. We measured agreement with Fleiss' kappa after converting each annotator's phrases into one label per post. The mean κ of 0.5743 indicates moderate agreement under [Landis and Koch (1977)](https://pubmed.ncbi.nlm.nih.gov/843571/).

The [final labels](dataset/final_aggregated/) were aggregated by token-level majority vote. Tokens where all three annotators disagreed were labeled O. The data was split into 3,200 training, 800 validation, and 1,000 test posts.

| Split | Posts | Exp_Positive | Exp_Negative |
| --- | --- | --- | --- |
| Train | 3,200 | 4,274 | 3,381 |
| Validation | 800 | 1,065 | 809 |
| Test | 1,000 | 1,281 | 1,003 |

## Model Training and Evaluation

We framed the task as token classification with BIO tags and fine-tuned six IndoBERT models (lite-base, base, and large, each in p1 and p2). All models were trained for 25 epochs, and the checkpoint with the best validation F1 was kept.

We evaluated each model on the test set at the phrase level. Strict matching requires the exact phrase and sentiment. Soft matching requires the same sentiment and at least one shared word.

| Model | Strict F1 | Soft F1 |
| --- | --- | --- |
| indobert-lite-base-p1 | 0.2190 | 0.6302 |
| indobert-lite-base-p2 | 0.2512 | 0.6838 |
| indobert-base-p1 | 0.2303 | 0.6709 |
| indobert-base-p2 | 0.2369 | 0.6539 |
| indobert-large-p1 | 0.2519 | 0.7009 |
| indobert-large-p2 | 0.2749 | 0.7285 |

indobert-large-p2 achieved the best strict and soft F1. Predictions and confusion matrices are in [final_evaluation/](final_evaluation/).

## Citation
The code and the data in this repository can be used for free, but if you want to publish a paper/publication using this code/data, please cite this publication:
**Muhammad Okky Ibrohim, Christofer Octovianto, Indra Budi, Naufal Zafran Fadil, Muhamad Hakim Nizami, and Arya Lesmana. 2026. Extraction of Sentiment Phrases Related to Environmental Sustainability Topics on Indonesian Instagram. (In the review process at [ACM Transactions on Asian and Low-Resource Language Information Processing (ACM TALLIP)](https://dl.acm.org/toc/tallip/justaccepted)).** 
## License
<a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/"><img alt="Creative Commons License" style="border-width:0" src="https://i.creativecommons.org/l/by-nc-sa/4.0/88x31.png" /></a><br />This work is licensed under a <a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/">Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License</a>.
