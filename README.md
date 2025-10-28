# Explainable Hypotheses-Aware Sequence Classification

## How to run
First install the requirements:
`pip install -r requirements.txt`

## Create datasets
Create dataset for movielens data with notebook 
`Code/DataCreation/create_movielens_dataset.ipynb`
or `Code/DataCreation/create_reduced_movielens_dataset.ipynb` for a reduced state set.

## Train models, one for each hypothesis
`python train_gpt_movielens.py --dataset romantic --save-path /path/to/save`
for the romantic hypothesis. Replace `romantic` with any of the other hypotheses: `action`, `comedy`, `drama`, `horror`, `sci-fi`.
For example, to train the action hypothesis model:
`python train_gpt_movielens.py --dataset action --save-path /path/to/save`

## Clustering and evaluation
Run the evaluation notebook in
`Code/Evaluation/sequence_clustering_movielens.ipynb`
