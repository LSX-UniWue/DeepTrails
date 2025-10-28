import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.tree import DecisionTreeClassifier
from sklearn import tree

from Code.Models.LightningGPT import GPT
from Code.Models.nanoGPT import GPTConfig


def train_decision_tree(df, max_depth, criterion, min_samples_split, min_samples_leaf, min_impurity_decrease):
    mlb = MultiLabelBinarizer()
    cat_labels_encoded = mlb.fit_transform(df['cat_label'])
    X = cat_labels_encoded
    y = df['best_hypothesis']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
    clf = DecisionTreeClassifier(random_state=42, max_depth=max_depth, criterion=criterion,
                                 min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                                 min_impurity_decrease=min_impurity_decrease)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    plt.figure(figsize=(20, 10))
    tree.plot_tree(clf, feature_names=mlb.classes_, class_names=clf.classes_, filled=True, rounded=True, fontsize=10)
    plt.show()
    return accuracy, clf, mlb, X

def load_model(model_path: str, walk_len=20, vocab=100, feature_embedding: int = 1):
    config = GPTConfig(
        block_size=walk_len+ 1,  # to be able to predict EOS in the end
        vocab_size=vocab + 2,  # 0 for BOS and 1 for EOS, all other tokens are thus shifted by 2
        n_layer=4,
        n_head=4,
        n_embd=16,
        feature_embd_dim=feature_embedding,
        bias=False,
    )
    model = GPT(config)
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu'))["state_dict"])
    model.eval()
    return model

def create_mixed_data(dataset, num_walks, selected_clusters, cluster_cats):
    combined = []
    walk_labels = []
    cat_labels = []
    for data in selected_clusters:
        combined.extend(dataset.data_walks[data][:num_walks])
        walk_labels.extend([data] * num_walks)
        cat_labels.extend([cluster_cats[selected_clusters.index(data)].copy() for _ in range(num_walks)])

    #add noisy cats
    random_cats = ["cat1", "cat2", "cat3", "cat4"]
    for i in range(0, len(cat_labels)):
        num_cats = np.random.randint(1,3)
        r_cats = np.random.permutation(random_cats)[:num_cats]
        for r in r_cats:
            cat_labels[i].append(r)
    #Shuffle data
    random_index = np.random.permutation(len(combined))
    combined = [combined[i] for i in random_index]
    cat_labels = [cat_labels[i] for i in random_index]
    walk_labels = [walk_labels[i] for i in random_index]
    return combined, walk_labels, cat_labels

def create_result_df(results, target_walkies):
    likeliest_tokens_ranked = results["logits"].argsort(2, descending=True)
    ranks = (target_walkies.unsqueeze(-1) == likeliest_tokens_ranked).nonzero()
    ranks_df = pd.DataFrame(ranks, columns=["sample", "step", "rank"])
    print(ranks_df)

    ranks_df["target_token"] = target_walkies.flatten()
    ranks_df["predicted_token"] = results["logits"].argmax(2).flatten()
    ranks_df["loss"] = results["loss"].flatten().detach().numpy()
    return ranks_df

def create_sample_df(hypotheses, walk_labels=None, cat_labels=None):
    sample_df = pd.concat([model["sample_loss"] for model in hypotheses.values()], axis=1, keys=hypotheses.keys())
    sample_df.columns = sample_df.columns.droplevel(1)
    sample_df["best_hypothesis"] = sample_df.idxmin(axis=1)
    if walk_labels is not None:
        sample_df["walk_label"] = walk_labels
    if cat_labels is not None:
        sample_df["cat_label"] = cat_labels
    return sample_df

def predictAndReason(X, clf, mlb):
    y_pred = clf.predict(X)
    node_indicator = clf.decision_path(X)
    feature = clf.tree_.feature
    threshold = clf.tree_.threshold
    path_descriptions = []
    for sample_id in range(0,len(X)):
        node_index = node_indicator.indices[node_indicator.indptr[sample_id]:node_indicator.indptr[sample_id + 1]]
        path_description = []
        for node_id in node_index:
            if feature[node_id] != tree._tree.TREE_UNDEFINED:
                feature_name = mlb.classes_[feature[node_id]]
                threshold_value = threshold[node_id]
                sample_value = X[sample_id, feature[node_id]]
                if sample_value <= threshold_value:
                    comparison = "<="
                else:
                    comparison = ">"
                path_description.append(f"{feature_name}{comparison}{threshold_value}")
        path_description.append(f"{y_pred[sample_id]}")
        path_descriptions.append(", ".join(path_description))

    return y_pred, path_descriptions

def plot_results_by(ranks_df, by, name):
    if by == "decoding_step":
        ranks_df.groupby("step").mean()["rank"].plot(
            xticks=list(range(21)),
            label= name + str(ranks_df.groupby("step").mean()),
            xlabel="decoding time step",
            ylabel="avg. rank",
        )
    elif by == "rank":
        ranks_df.groupby("rank").count()["step"].plot(
            label=name,
            xlabel="rank (lower is better)",
            ylabel="count (more at low ranks is better)",
        )
    elif by == "target_token":
        ranks_df.groupby("target_token").mean()["rank"].plot(
            label=name,
            xlabel="target token",
            ylabel="rank (lower is better)",
        )
    elif by == "predicted_token":
        ranks_df.groupby("predicted_token").mean()["rank"].plot(
            label=name,
            xlabel="predicted token",
            ylabel="rank (lower is better)",
        )
    else:
        raise NotImplementedError


def plot_walks(name: str, by: str, walkies: torch.IntTensor, model):
    input_walkies = torch.cat(
        [torch.LongTensor([0]).repeat(walkies.shape[0]).unsqueeze(1), (walkies + 2)],
        dim=1,
    )
    target_walkies = torch.cat(
        [(walkies + 2), torch.LongTensor([1]).repeat(walkies.shape[0]).unsqueeze(1)],
        dim=1,
    )

    results = model(input_walkies, target_walkies, return_last_hidden_state=True)
    likeliest_tokens_ranked = results["logits"].argsort(2, descending=True)
    ranks = (target_walkies.unsqueeze(-1) == likeliest_tokens_ranked).nonzero()

    ranks_df = pd.DataFrame(ranks, columns=["sample", "step", "rank"])
    ranks_df["target_token"] = target_walkies.flatten()
    ranks_df["predicted_token"] = results["logits"].argmax(2).flatten()

    if by == "decoding_step":
        ranks_df.groupby("step").mean()["rank"].plot(
            xticks=list(range(21)),
            label= name + f" ({results['loss'].item():.2f})",
            xlabel="decoding time step",
            ylabel="avg. rank",
        )
    elif by == "rank":
        ranks_df.groupby("rank").count()["step"].plot(
            label=name,
            xlabel="rank (lower is better)",
            ylabel="count (more at low ranks is better)",
        )
    elif by == "target_token":
        ranks_df.groupby("target_token").mean()["rank"].plot(
            label=name,
            xlabel="target token",
            ylabel="rank (lower is better)",
        )
    elif by == "predicted_token":
        ranks_df.groupby("predicted_token").mean()["rank"].plot(
            label=name,
            xlabel="predicted token",
            ylabel="rank (lower is better)",
        )
    else:
        raise NotImplementedError

    return results, ranks_df