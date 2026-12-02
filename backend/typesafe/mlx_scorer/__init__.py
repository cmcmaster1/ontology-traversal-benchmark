"""MLX-native one-pass option scorer with MLX-native training.

No torch: MLX autograd trains it and MLX serves it. See `train.py` for the training
loop and `model.py` for the architecture.
"""

from backend.typesafe.mlx_scorer.embedding_head import (
    EmbeddingHead,
    EmbeddingHeadBackend,
    EmbeddingSet,
    HeadConfig,
    HeadReport,
    build_embedding_head_backend,
    build_embeddings,
    load_embeddings,
    load_head,
    save_embeddings,
    save_head,
    train_head,
)
from backend.typesafe.mlx_scorer.encoder import DEFAULT_ENCODER_MODEL, EncoderCache, MlxPretrainedEncoder
from backend.typesafe.mlx_scorer.features import FeaturiserConfig, featurise, read_jsonl
from backend.typesafe.mlx_scorer.model import OptionScorer, ScorerConfig, load_checkpoint, save_checkpoint
from backend.typesafe.mlx_scorer.train import TrainReport, evaluate, train

__all__ = [
    "DEFAULT_ENCODER_MODEL",
    "EncoderCache",
    "EmbeddingHead",
    "EmbeddingHeadBackend",
    "EmbeddingSet",
    "FeaturiserConfig",
    "HeadConfig",
    "HeadReport",
    "MlxPretrainedEncoder",
    "build_embedding_head_backend",
    "build_embeddings",
    "load_embeddings",
    "load_head",
    "save_embeddings",
    "save_head",
    "train_head",
    "OptionScorer",
    "ScorerConfig",
    "TrainReport",
    "evaluate",
    "featurise",
    "load_checkpoint",
    "read_jsonl",
    "save_checkpoint",
    "train",
]
