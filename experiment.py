import json
import logging
from pathlib import Path

from dotenv import load_dotenv

from data_loader import (
    ClassificationData,
    ClusteringData,
    RetrievalData,
    STSData,
    load_all_datasets,
)
from evaluation import eval_classification, eval_clustering, eval_retrieval, eval_sts
from formatting import load_config, save_markdown_report
from models import ModelWrapper, encode_texts, load_model, unload_model

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s: %(message)s'
)
logger = logging.getLogger(__name__)


CONFIG = load_config()


def main() -> None:
    config = CONFIG
    logger.info("Starting experiment")

    retrieval_data, sts_data, cls_data, cluster_data = load_all_datasets(config)

    all_results = {}
    for model_config in config["models"]:
        wrapper = load_model(model_config)
        model_results = _run_all_tasks(
            wrapper,
            config,
            retrieval_data,
            sts_data,
            cls_data,
            cluster_data,
        )
        all_results[wrapper.short_name] = model_results
        unload_model(wrapper)

    _save_results(all_results)
    save_markdown_report()
    logger.info("Experiment completed")


def _run_all_tasks(
    wrapper: ModelWrapper,
    config: dict,
    retrieval_data: RetrievalData,
    sts_data: STSData,
    cls_data: ClassificationData,
    cluster_data: ClusteringData,
) -> dict:
    logger.info(f"Running all tasks for model: {wrapper.short_name}")

    retrieval_results = _run_retrieval_task(wrapper, config, retrieval_data)
    classification_results = _run_classification_task(wrapper, config, cls_data)
    sts_results = _run_sts_task(wrapper, config, sts_data)
    clustering_results = _run_clustering_task(wrapper, config, cluster_data)

    return {
        "retrieval": retrieval_results,
        "classification": classification_results,
        "sts": sts_results,
        "clustering": clustering_results,
    }


def _run_retrieval_task(wrapper: ModelWrapper, config: dict, retrieval_data: RetrievalData) -> dict:
    logger.info("Running retrieval task")
    batch_size = config["experiment"]["batch_size"]
    top_k = config["experiment"]["retrieval_top_k"]

    doc_ids = list(retrieval_data.corpus.keys())
    doc_texts = [retrieval_data.corpus[doc_id] for doc_id in doc_ids]

    query_ids = list(retrieval_data.queries.keys())
    query_texts = [retrieval_data.queries[qid] for qid in query_ids]
    qrels = retrieval_data.qrels

    logger.info("Evaluating retrieval with correct prefixes")
    query_emb_correct = encode_texts(
        wrapper,
        query_texts,
        task="retrieval",
        role="query",
        batch_size=batch_size,
    )
    doc_emb_correct = encode_texts(
        wrapper,
        doc_texts,
        task="retrieval",
        role="document",
        batch_size=batch_size,
    )
    correct_metrics = eval_retrieval(
        query_emb_correct, doc_emb_correct, query_ids, doc_ids, qrels, top_k,
    )

    logger.info("Evaluating retrieval without prefixes")
    query_emb_no_prefix = encode_texts(wrapper, query_texts, batch_size=batch_size)
    doc_emb_no_prefix = encode_texts(wrapper, doc_texts, batch_size=batch_size)
    no_prefix_metrics = eval_retrieval(
        query_emb_no_prefix, doc_emb_no_prefix, query_ids, doc_ids, qrels, top_k,
    )

    logger.info("Evaluating retrieval with wrong prefixes (docs get query prefix)")
    doc_emb_wrong = encode_texts(
        wrapper,
        doc_texts,
        task="retrieval",
        role="query",
        batch_size=batch_size,
    )
    wrong_metrics = eval_retrieval(
        query_emb_correct, doc_emb_wrong, query_ids, doc_ids, qrels, top_k,
    )

    return {
        "correct_prefix": correct_metrics,
        "no_prefix": no_prefix_metrics,
        "wrong_prefix": wrong_metrics,
    }


def _run_classification_task(wrapper: ModelWrapper, config: dict, cls_data: ClassificationData) -> dict:
    logger.info("Running classification task")
    batch_size = config["experiment"]["batch_size"]

    logger.info("Evaluating classification with correct prefix")
    train_emb_correct = encode_texts(
        wrapper,
        cls_data.train_texts,
        task="classification",
        batch_size=batch_size,
    )
    test_emb_correct = encode_texts(
        wrapper,
        cls_data.test_texts,
        task="classification",
        batch_size=batch_size,
    )
    correct_metrics = eval_classification(
        train_emb_correct,
        cls_data.train_labels,
        test_emb_correct,
        cls_data.test_labels,
    )

    logger.info("Evaluating classification without prefix")
    train_emb_no_prefix = encode_texts(wrapper, cls_data.train_texts, batch_size=batch_size)
    test_emb_no_prefix = encode_texts(wrapper, cls_data.test_texts, batch_size=batch_size)
    no_prefix_metrics = eval_classification(
        train_emb_no_prefix,
        cls_data.train_labels,
        test_emb_no_prefix,
        cls_data.test_labels,
    )

    return {
        "correct_prefix": correct_metrics,
        "no_prefix": no_prefix_metrics,
    }


def _run_sts_task(wrapper: ModelWrapper, config: dict, sts_data: STSData) -> dict:
    logger.info("Running STS task")
    batch_size = config["experiment"]["batch_size"]

    logger.info("Evaluating STS with correct prefix")
    emb_a_correct = encode_texts(
        wrapper,
        sts_data.sentences_a,
        task="sts",
        batch_size=batch_size,
    )
    emb_b_correct = encode_texts(
        wrapper,
        sts_data.sentences_b,
        task="sts",
        batch_size=batch_size,
    )
    correct_metrics = eval_sts(emb_a_correct, emb_b_correct, sts_data.scores)

    logger.info("Evaluating STS without prefix")
    emb_a_no_prefix = encode_texts(wrapper, sts_data.sentences_a, batch_size=batch_size)
    emb_b_no_prefix = encode_texts(wrapper, sts_data.sentences_b, batch_size=batch_size)
    no_prefix_metrics = eval_sts(emb_a_no_prefix, emb_b_no_prefix, sts_data.scores)

    return {
        "correct_prefix": correct_metrics,
        "no_prefix": no_prefix_metrics,
    }


def _run_clustering_task(wrapper: ModelWrapper, config: dict, cluster_data: ClusteringData) -> dict:
    logger.info("Running clustering task")
    batch_size = config["experiment"]["batch_size"]

    logger.info("Evaluating clustering with correct prefix")
    emb_correct = encode_texts(
        wrapper,
        cluster_data.texts,
        task="clustering",
        batch_size=batch_size,
    )
    correct_metrics = eval_clustering(emb_correct, cluster_data.labels, cluster_data.n_clusters)

    logger.info("Evaluating clustering without prefix")
    emb_no_prefix = encode_texts(wrapper, cluster_data.texts, batch_size=batch_size)
    no_prefix_metrics = eval_clustering(
        emb_no_prefix,
        cluster_data.labels,
        cluster_data.n_clusters,
    )

    return {
        "correct_prefix": correct_metrics,
        "no_prefix": no_prefix_metrics,
    }


def _save_results(results: dict) -> None:
    output_path = Path(__file__).parent / "results.json"
    logger.info(f"Saving results to {output_path}")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    logger.info("Results saved successfully")


if __name__ == "__main__":
    main()
