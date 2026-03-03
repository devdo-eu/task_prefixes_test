import gc
import logging
from dataclasses import dataclass

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


@dataclass
class ModelWrapper:
    name: str
    short_name: str
    model: SentenceTransformer
    prefix_strategy: str
    config: dict


def load_model(model_config: dict) -> ModelWrapper:
    model_id = model_config["model_id"]
    name = model_config["name"]
    short_name = model_config["short_name"]
    prefix_strategy = model_config["prefix_strategy"]

    logger.info(f"Loading model: {name} ({model_id})")
    model = SentenceTransformer(model_id, trust_remote_code=True)

    logger.info(f"Model loaded successfully with strategy: {prefix_strategy}")
    return ModelWrapper(
        name=name,
        short_name=short_name,
        model=model,
        prefix_strategy=prefix_strategy,
        config=model_config,
    )


def unload_model(wrapper: ModelWrapper) -> None:
    logger.info(f"Unloading model: {wrapper.name}")
    del wrapper.model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("Model unloaded")


def encode_texts(
    wrapper: ModelWrapper,
    texts: list[str],
    task: str | None = None,
    role: str | None = None,
    batch_size: int = 64,
) -> np.ndarray:
    if task is None:
        logger.debug(f"Encoding {len(texts)} texts without prefix")
        embeddings = wrapper.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=wrapper.config.get("normalize", False),
        )
        return np.array(embeddings)

    if wrapper.prefix_strategy == "prompt_name":
        prompt_name = _get_prompt_name(wrapper.config, task, role)
        logger.debug(f"Encoding {len(texts)} texts with prompt_name={prompt_name}")
        embeddings = wrapper.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            prompt_name=prompt_name,
            normalize_embeddings=wrapper.config.get("normalize", False),
        )
        return np.array(embeddings)

    if wrapper.prefix_strategy == "text_prepend":
        prefix = _get_text_prefix(wrapper.config, task, role)
        prefixed_texts = [f"{prefix}{text}" for text in texts]
        logger.debug(f"Encoding {len(texts)} texts with prepended prefix: {prefix}")
        embeddings = wrapper.model.encode(
            prefixed_texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=wrapper.config.get("normalize", False),
        )
        return np.array(embeddings)

    raise ValueError(f"Unknown prefix strategy: {wrapper.prefix_strategy}")


def _get_prompt_name(model_config: dict, task: str, role: str | None) -> str:
    prompt_names = model_config["prompt_names"]

    if task == "retrieval":
        if role == "query":
            return prompt_names["retrieval_query"]
        if role == "document":
            return prompt_names["retrieval_document"]
        raise ValueError(f"Invalid role for retrieval: {role}")

    if task == "classification":
        return prompt_names["classification"]

    if task == "sts":
        return prompt_names["sts"]

    if task == "clustering":
        return prompt_names["clustering"]

    raise ValueError(f"Unknown task: {task}")


def _get_text_prefix(model_config: dict, task: str, role: str | None) -> str:
    prefixes = model_config["prefixes"]

    if task == "retrieval":
        if role == "query":
            return prefixes["query"]
        if role == "document":
            return prefixes["passage"]
        raise ValueError(f"Invalid role for retrieval: {role}")

    if task in ("classification", "sts", "clustering"):
        return prefixes["symmetric"]

    raise ValueError(f"Unknown task: {task}")
