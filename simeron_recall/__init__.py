"""Simeron Recall: Drop-in encrypted dual-plane memory for local & cloud open-weight LLMs."""
from ._simd_cpu import HAS_NATIVE_SIMD, SIMD_BACKEND, get_num_threads, set_num_threads
from .bank import Packed1BitBank
from .chunking import chunk_documents, chunk_text
from .embedders import FastReranker, UniversalEmbedder
from .ivf import IVFRaBitQIndex
from .keyed_bm25 import KeyedBM25, fuse_qsg_cc
from .lexbloom import ZeroPlaintextLexBloom, fuse_dual_plane_scores, select_dual_plane_indices
from .memory import RecallMemory, RecallResponse
from .metadata import ColumnarMetadataStore
from .rabitq import ConformalRaBitQ
from .serialization import SRMSecurityError
from .store import RecallStore, SearchHit
from .zstd_store import EncryptedZstdVault

__all__ = [
    "RecallStore",
    "SearchHit",
    "RecallMemory",
    "RecallResponse",
    "UniversalEmbedder",
    "FastReranker",
    "Packed1BitBank",
    "EncryptedZstdVault",
    "ConformalRaBitQ",
    "IVFRaBitQIndex",
    "KeyedBM25",
    "fuse_qsg_cc",
    "ZeroPlaintextLexBloom",
    "fuse_dual_plane_scores",
    "select_dual_plane_indices",
    "ColumnarMetadataStore",
    "SRMSecurityError",
    "HAS_NATIVE_SIMD",
    "SIMD_BACKEND",
    "get_num_threads",
    "set_num_threads",
    "chunk_text",
    "chunk_documents",
]
__version__ = "1.2.1"
