import os
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from rdkit.ML.Scoring.Scoring import CalcBEDROC, CalcAUC, CalcEnrichment
def improved_rank_entropy_fusion(score1_list, score2_list, lambda_=2.0, mode='exp'):
    import numpy as np
    from scipy.stats import rankdata

    score1 = np.array(score1_list)
    score2 = np.array(score2_list)

    rank1 = rankdata(-score1, method='average')
    rank2 = rankdata(-score2, method='average')
    avg_rank = (rank1 + rank2) / 2

    inv_ranks = np.array([1.0 / rank1, 1.0 / rank2])
    probs = inv_ranks / np.sum(inv_ranks, axis=0)
    entropy = -np.sum(probs * np.log(probs + 1e-8), axis=0) / np.log(2)

    if mode == 'exp':
        fused_rank = avg_rank * np.exp(lambda_ * entropy)
    elif mode == 'var':
        var_rank = ((rank1 - avg_rank) ** 2 + (rank2 - avg_rank) ** 2) / 2
        fused_rank = avg_rank + lambda_ * var_rank
    elif mode == 'add':
        # fused_rank = avg_rank + lambda_ * entropy
        fused_rank = avg_rank
    else:
        raise ValueError("Unsupported mode")

    return -fused_rank  # fused score: higher = better


def re_new(y_true, y_score, ratio):
    fp = 0
    tp = 0
    p = sum(y_true)
    n = len(y_true) - p
    num = ratio * n
    sort_index = np.argsort(y_score)[::-1]
    for i in range(len(sort_index)):
        index = sort_index[i]
        if y_true[index] == 1:
            tp += 1
        else:
            fp += 1
            if fp >= num:
                break
    return (tp * n) / (p * fp)


def calc_re(y_true, y_score, ratio_list):
    res2 = {}

    for ratio in ratio_list:
        res2[str(ratio)] = re_new(y_true, y_score, ratio)

    return res2

def cal_metrics(y_true, y_score, alpha):
    """
    Calculate BEDROC score.

    Parameters:
    - y_true: true binary labels (0 or 1)
    - y_score: predicted scores or probabilities
    - alpha: parameter controlling the degree of early retrieval emphasis

    Returns:
    - BEDROC score
    """

    # concate res_single and labels
    scores = np.expand_dims(y_score, axis=1)
    y_true = np.expand_dims(y_true, axis=1)
    scores = np.concatenate((scores, y_true), axis=1)
    # inverse sort scores based on first column
    scores = scores[scores[:, 0].argsort()[::-1]]
    bedroc = CalcBEDROC(scores, 1, 80.5)
    count = 0
    # sort y_score, return index
    index = np.argsort(y_score)[::-1]
    for i in range(int(len(index) * 0.005)):
        if y_true[index[i]] == 1:
            count += 1
    auc = CalcAUC(scores, 1)
    ef_list = CalcEnrichment(scores, 1, [0.005, 0.01, 0.02, 0.05])
    ef = {
        "0.005": ef_list[0],
        "0.01": ef_list[1],
        "0.02": ef_list[2],
        "0.05": ef_list[3]
    }
    re_list = calc_re(y_true, y_score, [0.005, 0.01, 0.02, 0.05])
    return auc, bedroc, ef, re_list
    

def main(root_dir_1,root_dir_2, lambda_=2.0, alpha=20.0):
    auc_list = []
    ef_list = []
    bedroc_list = []

    re_list = {
        "0.005": [],
        "0.01": [],
        "0.02": [],
        "0.05": []
    }
    ef_list = {
        "0.005": [],
        "0.01": [],
        "0.02": [],
        "0.05": []
    }
    for subdir in os.listdir(root_dir_1):
        subpath1 = os.path.join(root_dir_1, subdir)
        subpath2 = os.path.join(root_dir_2, subdir)
        if not os.path.isdir(subpath1):
            continue
        try:
            label_path = os.path.join(subpath1, 'saved_labels.npy')
            res_path1 = os.path.join(subpath1, 'saved_preds.npy')
            res_path2 = os.path.join(subpath2, 'saved_preds.npy')

            labels = np.load(label_path)
            score1 = np.load(res_path1)
            score2 = np.load(res_path2)


            fused_score = improved_rank_entropy_fusion(score1, score2, lambda_=1.4, mode='exp')
            auc, bedroc, ef, re = cal_metrics(labels, fused_score, 80.5)
            auc_list.append(auc)
            bedroc_list.append(bedroc)
            for key in ef:
                ef_list[key].append(ef[key])
            for key in re_list:
                re_list[key].append(re[key])

        

        except Exception as e:
            print(f"Skipped {subdir} due to error: {e}")

    print("auc mean", np.mean(auc_list))
    print("bedroc mean", np.mean(bedroc_list))

    for key in ef_list:
        print("ef", key, "mean", np.mean(ef_list[key]))

    for key in re_list:
        print("re", key, "mean", np.mean(re_list[key]))


main('','')


