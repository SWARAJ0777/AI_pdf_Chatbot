"""Retrieval-Augmented Generation pipeline service."""
import json
from typing import List, Dict, Any, Optional, AsyncGenerator
from datetime import datetime
from langchain_openai import ChatOpenAI
from langchain.schema import SystemMessage, HumanMessage, AIMessage
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
import structlog
from app.config import get_settings
from app.services.vector_store import vector_service
from app.core.cache import cache_get, cache_set

settings = get_settings()
logger = structlog.get_logger()


CITATION_PROMPT = """You are an expert AI research assistant. Answer the user's question based ONLY on the provided document context.

CRITICAL RULES:
1. ALWAYS cite your sources using [Page X] format inline with your answer
2. If the answer isn't in the context, say "I cannot find this information in the uploaded documents."
3. Be concise but thorough
4. Use markdown formatting for readability
5. Highlight key terms in **bold**

Context from documents:
{context}

Question: {input}

Provide a well-structured answer with citations:"""


COMPARE_PROMPT = """Compare and analyze the following documents. Identify:
1. Key similarities
2. Important differences and contradictions
3. Complementary information
4. Overall synthesis

Documents:
{context}

Analysis:"""


SUMMARIZE_PROMPT = """Create a comprehensive summary of the following document. Include:
1. Main thesis/purpose
2. Key points (bullet points)
3. Important findings or conclusions
4. Action items (if any)

Document:
{context}

Summary:"""


FLASHCARD_PROMPT = """Generate study flashcards from the following content. Format as JSON array:
[{{"front": "question/prompt", "back": "answer/explanation"}}]

Content:
{context}

Flashcards (JSON only):"""


QUIZ_PROMPT = """Generate a multiple-choice quiz from the following content. Format as JSON:
{{
  "title": "Quiz Title",
  "questions": [
    {{
      "question": "Question text?",
      "options": ["A) option1", "B) option2", "C) option3", "D) option4"],
      "correct_answer": "B",
      "explanation": "Why B is correct"
    }}
  ]
}}

Content:
{context}

Quiz (JSON only):"""


class RAGService:
    """RAG pipeline with multiple capabilities."""

    def __init__(self):
        self.llm = ChatOpenAI(
            model=settings.OPENAI_MODEL,
            temperature=0.3,
            max_tokens=settings.MAX_TOKENS,
            openai_api_key=settings.OPENAI_API_KEY,
            streaming=True
        )

    async def chat(
        self,
        user_id: str,
        query: str,
        document_ids: List[str],
        chat_history: List[Dict[str, str]] = None,
        system_prompt: Optional[str] = None
    ) -> AsyncGenerator[str, None]:
        """Stream chat response with citations."""

        # Retrieve relevant chunks
        results = await vector_service.search(
            user_id=user_id,
            query=query,
            document_ids=document_ids,
            top_k=settings.TOP_K_RETRIEVAL
        )

        if not results:
            yield json.dumps({
                "type": "answer",
                "content": "I cannot find relevant information in the uploaded documents. Please try rephrasing your question or upload different documents."
            })
            return

        # Build context with citations
        context_parts = []
        citations = []
        for i, result in enumerate(results):
            context_parts.append(f"[Source {i+1}] Page {result['page_number']}: {result['content']}")
            citations.append({
                "index": i + 1,
                "page_number": result["page_number"],
                "document_id": result["document_id"],
                "chunk_id": result["chunk_id"],
                "text": result["content"][:200] + "..." if len(result["content"]) > 200 else result["content"],
                "relevance_score": result["relevance_score"]
            })

        context = "\n\n".join(context_parts)

        # Build messages
        messages = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        else:
            messages.append(SystemMessage(content=CITATION_PROMPT.format(context=context, input=query)))

        # Add chat history
        if chat_history:
            for msg in chat_history[-10:]:  # Last 10 messages
                if msg["role"] == "user":
                    messages.append(HumanMessage(content=msg["content"]))
                else:
                    messages.append(AIMessage(content=msg["content"]))

        messages.append(HumanMessage(content=query))

        # Stream response
        full_response = ""
        async for chunk in self.llm.astream(messages):
            content = chunk.content if hasattr(chunk, 'content') else str(chunk)
            full_response += content
            yield json.dumps({"type": "token", "content": content})

        # Send citations
        yield json.dumps({"type": "citations", "citations": citations})
        yield json.dumps({"type": "done", "full_response": full_response})

    async def summarize(
        self,
        user_id: str,
        document_ids: List[str]
    ) -> Dict[str, Any]:
        """Generate document summary."""
        results = await vector_service.search(
            user_id=user_id,
            query="main content key findings summary overview",
            document_ids=document_ids,
            top_k=10
        )

        context = "\n\n".join([r["content"] for r in results])

        messages = [
            SystemMessage(content=SUMMARIZE_PROMPT.format(context=context))
        ]

        response = await self.llm.ainvoke(messages)

        return {
            "summary": response.content,
            "document_ids": document_ids,
            "generated_at": datetime.utcnow().isoformat()
        }

    async def compare_documents(
        self,
        user_id: str,
        document_ids: List[str]
    ) -> Dict[str, Any]:
        """Compare multiple documents."""
        all_results = []
        for doc_id in document_ids:
            results = await vector_service.search(
                user_id=user_id,
                query="main content overview key points",
                document_ids=[doc_id],
                top_k=5
            )
            all_results.extend(results)

        context = "\n\n---\n\n".join([
            f"Document {r['document_id']} (Page {r['page_number']}): {r['content']}"
            for r in all_results
        ])

        messages = [
            SystemMessage(content=COMPARE_PROMPT.format(context=context))
        ]

        response = await self.llm.ainvoke(messages)

        return {
            "comparison": response.content,
            "document_ids": document_ids,
            "generated_at": datetime.utcnow().isoformat()
        }

    async def generate_flashcards(
        self,
        user_id: str,
        document_ids: List[str]
    ) -> List[Dict[str, str]]:
        """Generate flashcards from documents."""
        results = await vector_service.search(
            user_id=user_id,
            query="important concepts definitions facts",
            document_ids=document_ids,
            top_k=8
        )

        context = "\n\n".join([r["content"] for r in results])

        messages = [
            SystemMessage(content=FLASHCARD_PROMPT.format(context=context))
        ]

        response = await self.llm.ainvoke(messages)

        try:
            flashcards = json.loads(response.content)
            return flashcards if isinstance(flashcards, list) else []
        except json.JSONDecodeError:
            logger.error("Failed to parse flashcards JSON")
            return []

    async def generate_quiz(
        self,
        user_id: str,
        document_ids: List[str]
    ) -> Dict[str, Any]:
        """Generate quiz from documents."""
        results = await vector_service.search(
            user_id=user_id,
            query="important facts concepts questions test knowledge",
            document_ids=document_ids,
            top_k=10
        )

        context = "\n\n".join([r["content"] for r in results])

        messages = [
            SystemMessage(content=QUIZ_PROMPT.format(context=context))
        ]

        response = await self.llm.ainvoke(messages)

        try:
            quiz = json.loads(response.content)
            return quiz
        except json.JSONDecodeError:
            logger.error("Failed to parse quiz JSON")
            return {"title": "Quiz", "questions": []}


rag_service = RAGService()
