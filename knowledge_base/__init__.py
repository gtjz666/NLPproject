"""
Knowledge Base 包初始化
"""
from knowledge_base.loader import load_documents, load_document
from knowledge_base.chunker import chunk_documents, split_text

__all__ = ["load_documents", "load_document", "chunk_documents", "split_text"]
