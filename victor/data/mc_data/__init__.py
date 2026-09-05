"""mc_data: training data pipeline for the Victor Memory Caching (MC) project.

Public API (this is the interface Victor-Model's training code imports;
per CONVENTIONS.md, Victor-Data owns this and it should not be duplicated
in model/):

    Config:      `DataPipelineConfig`, `FineWebSourceConfig`,
                 `DownloadConfig`, `TokenizerConfig`, `TokenizeConfig`,
                 `CurriculumConfig`, `CurriculumStage`,
                 `load_config`, `save_config`.
    Tokenizer:   `Tokenizer`, `load_tokenizer`.
    Sourcing:    `iter_fineweb_documents`, `iter_fineweb_documents_with_stats`.
    Build:       `build_sample.run` (fetch -> clean -> tokenize -> write).
    Loading:     `load_token_shard`, `CurriculumTokenDataset`,
                 `curriculum_collate_fn`.

See victor/data/README.md for dataset choice justification, the sample
actually built, token counts, and quality spot-checks; and
victor/docs/PROJECT.md / CONVENTIONS.md for the project roadmap and
cross-agent conventions this package follows.
"""

from . import build_sample
from .config import (
    CurriculumConfig,
    CurriculumStage,
    DataPipelineConfig,
    DownloadConfig,
    FineWebSourceConfig,
    TokenizeConfig,
    TokenizerConfig,
    load_config,
    save_config,
)
from .dataset import CurriculumTokenDataset, curriculum_collate_fn, load_token_shard
from .source import (
    FetchStats,
    RangeHTTPFile,
    iter_fineweb_documents,
    iter_fineweb_documents_with_stats,
)
from .tokenizer import Tokenizer, load_tokenizer

__all__ = [
    "build_sample",
    "CurriculumConfig",
    "CurriculumStage",
    "CurriculumTokenDataset",
    "DataPipelineConfig",
    "DownloadConfig",
    "FetchStats",
    "FineWebSourceConfig",
    "RangeHTTPFile",
    "Tokenizer",
    "TokenizeConfig",
    "TokenizerConfig",
    "curriculum_collate_fn",
    "iter_fineweb_documents",
    "iter_fineweb_documents_with_stats",
    "load_config",
    "load_token_shard",
    "load_tokenizer",
    "save_config",
]
