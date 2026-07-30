"""Vector store service for embeddings and semantic search."""
import os
import uuid
from typing import List, Dict, Any, Optional
import numpy as np
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS, Chroma
from langchain_pinecone import PineconeVectorStore
from langchain.schema import Document as LangchainDocument
import structlog
from app.config import get_settings

settings = get_settings()
logger = structlog.get_logger()


class VectorStoreService:
    """Unified vector store interface supporting multiple backends."""

    def __init__(self):
        self.embeddings = OpenAIEmbeddings(
            model=settings.OPENAI_EMBEDDING_MODEL,
            openai_api_key=settings.OPENAI_API_KEY
        )
        self.store_type = settings.VECTOR_STORE
        self._stores: Dict[str, Any] = {}

    def _get_collection_name(self, user_id: str) -> str:
        return f"user_{str(user_id).replace('-', '_')}"

    async def create_collection(self, user_id: str) -> str:
        """Create a new vector collection for a user."""
        collection_name = self._get_collection_name(user_id)

        if self.store_type == "chroma":
            persist_dir = f"/tmp/chroma/{collection_name}"
            os.makedirs(persist_dir, exist_ok=True)
            self._stores[collection_name] = Chroma(
                collection_name=collection_name,
                embedding_function=self.embeddings,
                persist_directory=persist_dir
            )

        elif self.store_type == "pinecone":
            self._stores[collection_name] = PineconeVectorStore(
                index_name=settings.PINECONE_INDEX_NAME,
                embedding=self.embeddings,
                namespace=collection_name
            )

        logger.info("Created vector collection", collection=collection_name)
        return collection_name

    async def add_documents(
        self,
        user_id: str,
        documents: List[Dict[str, Any]],
        collection_name: Optional[str] = None
    ) -> List[str]:
        """Add document chunks to vector store."""
        collection = collection_name or self._get_collection_name(user_id)

        if collection not in self._stores:
            await self.create_collection(user_id)

        store = self._stores[collection]

        lc_docs = []
        for doc in documents:
            lc_doc = LangchainDocument(
                page_content=doc["content"],
                metadata={
                    "chunk_id": doc.get("id", str(uuid.uuid4())),
                    "document_id": doc["document_id"],
                    "page_number": doc.get("page_number", 1),
                    "section_title": doc.get("section_title", ""),
                    "chunk_index": doc.get("chunk_index", 0),
                    "surrounding_text": doc.get("surrounding_text", "")
                }
            )
            lc_docs.append(lc_doc)

        ids = store.add_documents(lc_docs)

        if self.store_type == "chroma":
            store.persist()

        logger.info("Added documents to vector store", count=len(lc_docs), collection=collection)
        return ids

    async def search(
        self,
        user_id: str,
        query: str,
        document_ids: Optional[List[str]] = None,
        top_k: int = 5,
        collection_name: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Semantic search with optional document filtering."""
        collection = collection_name or self._get_collection_name(user_id)

        if collection not in self._stores:
            logger.warning("Collection not found", collection=collection)
            return []

        store = self._stores[collection]

        filter_dict = {}
        if document_ids:
            filter_dict = {"document_id": {"$in": document_ids}}

        results = store.similarity_search_with_score(
            query,
            k=top_k,
            filter=filter_dict if filter_dict else None
        )

        formatted_results = []
        for doc, score in results:
            formatted_results.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "relevance_score": float(score),
                "page_number": doc.metadata.get("page_number", 1),
                "document_id": doc.metadata.get("document_id"),
                "chunk_id": doc.metadata.get("chunk_id")
            })

        return formatted_results

    async def delete_document(self, user_id: str, document_id: str):
        """Delete all chunks for a document."""
        collection = self._get_collection_name(user_id)
        if collection in self._stores:
            store = self._stores[collection]
            try:
                store.delete(filter={"document_id": document_id})
                logger.info("Deleted document from vector store", document_id=document_id)
            except Exception as e:
                logger.error("Error deleting document", error=str(e))


vector_service = VectorStoreService()
