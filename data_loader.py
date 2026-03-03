import logging
from dataclasses import dataclass

from datasets import load_dataset

logger = logging.getLogger(__name__)


@dataclass
class RetrievalData:
    corpus: dict[str, str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]


@dataclass
class STSData:
    sentences_a: list[str]
    sentences_b: list[str]
    scores: list[float]


@dataclass
class ClassificationData:
    train_texts: list[str]
    train_labels: list[int]
    test_texts: list[str]
    test_labels: list[int]


@dataclass
class ClusteringData:
    texts: list[str]
    labels: list[int]
    n_clusters: int


def load_retrieval(config: dict) -> RetrievalData:
    dataset_name = config["datasets"]["retrieval"]["name"]
    split = config["datasets"]["retrieval"]["split"]
    logger.info(f"Loading retrieval dataset: {dataset_name} ({split})")

    corpus_ds = load_dataset(dataset_name, "corpus", split=split)
    queries_ds = load_dataset(dataset_name, "queries", split=split)
    qrels_ds = load_dataset(dataset_name, "default", split=split)

    corpus = {}
    for row in corpus_ds:
        doc_id = str(row["_id"])
        title = row.get("title", "")
        text = row["text"]
        full_text = f"{title} {text}".strip() if title else text
        corpus[doc_id] = full_text

    queries = {str(row["_id"]): row["text"] for row in queries_ds}

    qrels: dict[str, dict[str, int]] = {}
    for row in qrels_ds:
        qid = str(row["query-id"])
        did = str(row["corpus-id"])
        score = int(row["score"])
        if qid not in qrels:
            qrels[qid] = {}
        qrels[qid][did] = score

    logger.info(f"Loaded {len(corpus)} corpus docs, {len(queries)} queries, {len(qrels)} qrels entries")
    return RetrievalData(corpus=corpus, queries=queries, qrels=qrels)


def load_sts(config: dict) -> STSData:
    dataset_name = config["datasets"]["sts"]["name"]
    split = config["datasets"]["sts"]["split"]
    logger.info(f"Loading STS dataset: {dataset_name} ({split})")

    ds = load_dataset(dataset_name, split=split)

    sentences_a = ds["sentence1"]
    sentences_b = ds["sentence2"]
    scores = ds["score"]

    logger.info(f"Loaded {len(scores)} STS pairs")
    return STSData(
        sentences_a=list(sentences_a),
        sentences_b=list(sentences_b),
        scores=list(scores),
    )


def load_classification(config: dict) -> ClassificationData:
    dataset_name = config["datasets"]["classification"]["name"]
    train_split = config["datasets"]["classification"]["train_split"]
    test_split = config["datasets"]["classification"]["test_split"]
    logger.info(f"Loading classification dataset: {dataset_name}")

    train_ds = load_dataset(dataset_name, split=train_split)
    test_ds = load_dataset(dataset_name, split=test_split)

    train_texts = list(train_ds["text"])
    test_texts = list(test_ds["text"])

    unique_labels = sorted(set(train_ds["label"]) | set(test_ds["label"]))
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}

    train_labels = [label_to_idx[label] for label in train_ds["label"]]
    test_labels = [label_to_idx[label] for label in test_ds["label"]]

    logger.info(f"Loaded {len(train_texts)} train, {len(test_texts)} test samples")
    return ClassificationData(
        train_texts=train_texts,
        train_labels=train_labels,
        test_texts=test_texts,
        test_labels=test_labels,
    )


def load_clustering(config: dict) -> ClusteringData:
    dataset_name = config["datasets"]["clustering"]["name"]
    split = config["datasets"]["clustering"]["split"]
    n_clusters = config["datasets"]["clustering"]["n_clusters"]
    logger.info(f"Loading clustering dataset: {dataset_name} ({split})")

    ds = load_dataset(dataset_name, split=split)

    if "sentences" in ds.column_names:
        texts = list(ds["sentences"])
    else:
        texts = list(ds["text"])

    if "labels" in ds.column_names:
        raw_labels = list(ds["labels"])
    else:
        raw_labels = list(ds["label"])

    unique_labels = sorted(set(raw_labels))
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    labels = [label_to_idx[label] for label in raw_labels]

    logger.info(f"Loaded {len(texts)} texts, {n_clusters} clusters")
    return ClusteringData(texts=texts, labels=labels, n_clusters=n_clusters)


def load_all_datasets(
    config: dict,
) -> tuple[RetrievalData, STSData, ClassificationData, ClusteringData]:
    logger.info("Loading all datasets")
    retrieval_data = load_retrieval(config)
    sts_data = load_sts(config)
    classification_data = load_classification(config)
    clustering_data = load_clustering(config)
    logger.info("All datasets loaded successfully")
    return retrieval_data, sts_data, classification_data, clustering_data
