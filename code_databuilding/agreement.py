from aggregator import convert2doclevel
import argparse
from sklearn.metrics import cohen_kappa_score
from nltk import agreement
import pandas as pd
import numpy as np


def cohen(file_path_1 ,file_path_2 ,file_path_3 ,file_path_4):
    doclevel_1 = convert2doclevel(file_path_1)
    doclevel_2 = convert2doclevel(file_path_2)
    doclevel_3 = convert2doclevel(file_path_3)
    doclevel_4 = convert2doclevel(file_path_4)
    mode = ["majority","majority_mix","mix"]
    cohen_12 = [cohen_kappa_score(doclevel_1.majority ,doclevel_2.majority),
    cohen_kappa_score(doclevel_1.majority_mix ,doclevel_2.majority_mix),
    cohen_kappa_score ( doclevel_1 .mix , doclevel_2 . mix )]
    cohen_13 = [cohen_kappa_score(doclevel_1.majority ,doclevel_3.majority),
    cohen_kappa_score(doclevel_1.majority_mix ,doclevel_3.majority_mix),
    cohen_kappa_score ( doclevel_1 .mix , doclevel_3 . mix )]
    cohen_14 = [cohen_kappa_score(doclevel_1.majority ,doclevel_4.majority),
    cohen_kappa_score(doclevel_1.majority_mix ,doclevel_4.majority_mix),
    cohen_kappa_score ( doclevel_1 .mix , doclevel_4 . mix )]
    cohen_23 = [cohen_kappa_score(doclevel_2.majority ,doclevel_3.majority),
    cohen_kappa_score(doclevel_2.majority_mix ,doclevel_3.majority_mix),
    cohen_kappa_score ( doclevel_2 .mix , doclevel_3 . mix )]
    cohen_24 = [cohen_kappa_score(doclevel_2.majority ,doclevel_4.majority),
    cohen_kappa_score(doclevel_2.majority_mix ,doclevel_4.majority_mix),
    cohen_kappa_score ( doclevel_2 .mix , doclevel_4 . mix )]
    cohen_34 = [cohen_kappa_score(doclevel_3.majority ,doclevel_4.majority),
    cohen_kappa_score(doclevel_3.majority_mix ,doclevel_4.majority_mix),
    cohen_kappa_score ( doclevel_3 .mix , doclevel_4 . mix )]
    df_cohen = pd.DataFrame({"mode":mode ,"cohen_author_vs_cohen_ann_1":cohen_12 ,
                       "cohen_author_vs_cohen_ann_2":cohen_13 ,
                       "cohen_author_vs_cohen_ann_3":cohen_14 ,
                       "cohen_ann_1_vs_cohen_ann_2":cohen_23 ,
                       "cohen_ann_1_vs_cohen_ann_3":cohen_24 ,
                       "cohen_ann_2_vs_cohen_ann_3": cohen_34 })
    return df_cohen


def single_fleiss(label_1 ,label_2 ,label_3):
    taskdata=[[0,str(i),str(label_1[i])] for i in range(0,len(label_1))]+[[1,str(i),str(label_2[i])] for i in range(0,len(label_2))]+[[2,str(i),str(label_3[i])] for i in range(0,len(label_3))]
    ratingtask = agreement.AnnotationTask(data=taskdata)
    return ratingtask.multi_kappa()


def fleiss ( file_path_1 , file_path_2 , file_path_3 , chunk =1) :
    doclevel_1 = convert2doclevel(file_path_1)
    doclevel_2 = convert2doclevel(file_path_2)
    doclevel_3 = convert2doclevel(file_path_3)
    fleiss_majority = single_fleiss(doclevel_1.majority ,doclevel_2.majority ,doclevel_3.majority)
    fleiss_majoritymix = single_fleiss(doclevel_1.majority_mix ,doclevel_2.majority_mix ,doclevel_3.majority_mix)
    fleiss_mix = single_fleiss(doclevel_1.mix,doclevel_2.mix,doclevel_3.mix)
    mean = (fleiss_majority+fleiss_majoritymix+fleiss_mix)/3
    df_fleiss = pd . DataFrame ({ "chunk" :[ chunk ],"majority" :[ fleiss_majority ],"majority_mix" :[ fleiss_majoritymix ],
                              "mix" :[ fleiss_mix ],"mean_fleiss": mean })
    return df_fleiss


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ann_1", default="dataset/each_annotator/ann_1_masked.jsonl")
    parser.add_argument("--ann_2", default="dataset/each_annotator/ann_2_masked.jsonl")
    parser.add_argument("--ann_3", default="dataset/each_annotator/ann_3_masked.jsonl")
    args = parser.parse_args()

    ## Calculate Fleiss' Kappa
    print(fleiss(args.ann_1, args.ann_2, args.ann_3))
