import logging

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import adjusted_rand_score, silhouette_score, v_measure_score

logger = logging.getLogger(__name__)


def eval_retrieval(
    query_emb: np.ndarray,
    doc_emb: np.ndarray,
    query_ids: list[str],
    doc_ids: list[str],
    qrels: dict[str, dict[str, int]],
    top_k: int = 10,
) -> dict:
    logger.debug(f"Evaluating retrieval with {len(query_emb)} queries, {len(doc_emb)} docs")

    query_norms = np.linalg.norm(query_emb, axis=1, keepdims=True)
    doc_norms = np.linalg.norm(doc_emb, axis=1, keepdims=True)
    query_emb_normed = query_emb / np.maximum(query_norms, 1e-10)
    doc_emb_normed = doc_emb / np.maximum(doc_norms, 1e-10)
    similarity_matrix = query_emb_normed @ doc_emb_normed.T

    mrr_scores = []
    recall_scores = []
    ndcg_scores = []

    for i, query_id in enumerate(query_ids):
        if query_id not in qrels:
            continue
        similarities = similarity_matrix[i]
        top_indices = np.argsort(similarities)[::-1][:top_k]
        top_doc_ids = [doc_ids[idx] for idx in top_indices]

        relevant_docs = qrels[query_id]

        mrr = _calculate_mrr(top_doc_ids, relevant_docs)
        recall = _calculate_recall_at_k(top_doc_ids, relevant_docs)
        ndcg = _calculate_ndcg_at_k(top_doc_ids, relevant_docs, top_k)

        mrr_scores.append(mrr)
        recall_scores.append(recall)
        ndcg_scores.append(ndcg)

    return {
        "mrr": float(np.mean(mrr_scores)),
        "recall@10": float(np.mean(recall_scores)),
        "ndcg@10": float(np.mean(ndcg_scores)),
    }


def eval_sts(
    emb_a: np.ndarray,
    emb_b: np.ndarray,
    gold_scores: list[float],
) -> dict:
    logger.debug(f"Evaluating STS with {len(emb_a)} pairs")

    cosine_similarities = []
    for i in range(len(emb_a)):
        a_norm = emb_a[i] / np.linalg.norm(emb_a[i])
        b_norm = emb_b[i] / np.linalg.norm(emb_b[i])
        cosine_sim = np.dot(a_norm, b_norm)
        cosine_similarities.append(cosine_sim)

    spearman_corr, _ = spearmanr(cosine_similarities, gold_scores)
    pearson_corr, _ = pearsonr(cosine_similarities, gold_scores)

    return {
        "spearman": float(spearman_corr),
        "pearson": float(pearson_corr),
    }


def eval_classification(
    train_emb: np.ndarray,
    train_labels: list[int],
    test_emb: np.ndarray,
    test_labels: list[int],
) -> dict:
    logger.debug(f"Evaluating classification with {len(train_emb)} train, {len(test_emb)} test samples")

    clf = LogisticRegressionCV(max_iter=1000, random_state=42, cv=5)
    clf.fit(train_emb, train_labels)
    predictions = clf.predict(test_emb)

    accuracy = np.mean(np.array(predictions) == np.array(test_labels))

    return {"accuracy": float(accuracy)}


def eval_clustering(
    emb: np.ndarray,
    labels: list[int],
    n_clusters: int,
) -> dict:
    logger.debug(f"Evaluating clustering with {len(emb)} samples, {n_clusters} clusters")

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    predicted_labels = kmeans.fit_predict(emb)

    v_measure = v_measure_score(labels, predicted_labels)
    ari = adjusted_rand_score(labels, predicted_labels)
    silhouette = silhouette_score(emb, predicted_labels)

    return {
        "v_measure": float(v_measure),
        "ari": float(ari),
        "silhouette": float(silhouette),
    }


def _calculate_mrr(top_doc_ids: list[str], relevant_docs: dict[str, int]) -> float:
    for rank, doc_id in enumerate(top_doc_ids, start=1):
        if doc_id in relevant_docs:
            return 1.0 / rank
    return 0.0


def _calculate_recall_at_k(top_doc_ids: list[str], relevant_docs: dict[str, int]) -> float:
    if not relevant_docs:
        return 0.0

    retrieved_relevant = sum(1 for doc_id in top_doc_ids if doc_id in relevant_docs)
    return retrieved_relevant / len(relevant_docs)


def _calculate_ndcg_at_k(
    top_doc_ids: list[str],
    relevant_docs: dict[str, int],
    k: int,
) -> float:
    dcg = 0.0
    for rank, doc_id in enumerate(top_doc_ids, start=1):
        if doc_id in relevant_docs:
            relevance = relevant_docs[doc_id]
            dcg += relevance / np.log2(rank + 1)

    if not relevant_docs:
        return 0.0

    sorted_relevances = sorted(relevant_docs.values(), reverse=True)[:k]
    idcg = sum(rel / np.log2(rank + 1) for rank, rel in enumerate(sorted_relevances, start=1))

    if idcg == 0.0:
        return 0.0

    return dcg / idcg
