"""Chat router with streaming WebSocket support."""
import json
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from pydantic import BaseModel
from datetime import datetime

from app.core.database import get_db
from app.core.auth import get_current_user, oauth2_scheme
from app.models.user import User
from app.models.document import ChatSession, ChatMessage
from app.services.rag_service import rag_service

router = APIRouter(prefix="/chat", tags=["Chat"])


class ChatRequest(BaseModel):
    message: str
    document_ids: List[str]
    session_id: Optional[str] = None
    model: Optional[str] = "gpt-4o"
    temperature: Optional[float] = 0.3


class ChatMessageResponse(BaseModel):
    id: str
    role: str
    content: str
    citations: List[dict]
    created_at: str

    class Config:
        from_attributes = True


class ChatSessionResponse(BaseModel):
    id: str
    title: Optional[str]
    document_ids: List[str]
    model: str
    created_at: str
    updated_at: str
    message_count: int

    class Config:
        from_attributes = True


@router.post("/sessions")
async def create_session(
    document_ids: List[str],
    title: Optional[str] = None,
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db)
):
    """Create a new chat session."""
    user = await get_current_user(db, token)
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized")

    session = ChatSession(
        user_id=user.id,
        document_ids=document_ids,
        title=title or "New Chat"
    )
    db.add(session)
    await db.commit()
    await db.refresh(session)

    return session


@router.get("/sessions", response_model=List[ChatSessionResponse])
async def list_sessions(
    page: int = 1,
    limit: int = 20,
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db)
):
    """List user's chat sessions."""
    user = await get_current_user(db, token)
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized")

    result = await db.execute(
        select(ChatSession)
        .where(ChatSession.user_id == user.id)
        .order_by(ChatSession.updated_at.desc())
        .offset((page - 1) * limit)
        .limit(limit)
    )
    sessions = result.scalars().all()

    # Add message count
    response = []
    for session in sessions:
        msg_count = await db.execute(
            select(func.count()).select_from(ChatMessage).where(ChatMessage.session_id == session.id)
        )
        session_dict = {
            "id": str(session.id),
            "title": session.title,
            "document_ids": session.document_ids,
            "model": session.model,
            "created_at": session.created_at.isoformat(),
            "updated_at": session.updated_at.isoformat(),
            "message_count": msg_count.scalar()
        }
        response.append(session_dict)

    return response


@router.get("/sessions/{session_id}/messages", response_model=List[ChatMessageResponse])
async def get_messages(
    session_id: str,
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db)
):
    """Get messages for a chat session."""
    user = await get_current_user(db, token)
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized")

    result = await db.execute(
        select(ChatSession).where(ChatSession.id == session_id, ChatSession.user_id == user.id)
    )
    session = result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.asc())
    )
    messages = result.scalars().all()

    return messages


@router.post("/sessions/{session_id}/messages")
async def send_message(
    session_id: str,
    request: ChatRequest,
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db)
):
    """Send a message and get response (non-streaming)."""
    user = await get_current_user(db, token)
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized")

    result = await db.execute(
        select(ChatSession).where(ChatSession.id == session_id, ChatSession.user_id == user.id)
    )
    session = result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    # Save user message
    user_msg = ChatMessage(
        session_id=session_id,
        role="user",
        content=request.message
    )
    db.add(user_msg)
    await db.commit()

    # Get chat history
    result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.asc())
    )
    history = [
        {"role": msg.role, "content": msg.content}
        for msg in result.scalars().all()
    ]

    # Generate response
    full_response = ""
    citations = []

    async for chunk in rag_service.chat(
        user_id=str(user.id),
        query=request.message,
        document_ids=request.document_ids or session.document_ids,
        chat_history=history[:-1]
    ):
        data = json.loads(chunk)
        if data["type"] == "token":
            full_response += data["content"]
        elif data["type"] == "citations":
            citations = data["citations"]

    # Save assistant message
    assistant_msg = ChatMessage(
        session_id=session_id,
        role="assistant",
        content=full_response,
        citations=citations
    )
    db.add(assistant_msg)
    await db.commit()
    await db.refresh(assistant_msg)

    return assistant_msg


@router.websocket("/ws/{session_id}")
async def chat_websocket(websocket: WebSocket, session_id: str):
    """WebSocket endpoint for real-time streaming chat."""
    await websocket.accept()

    try:
        while True:
            data = await websocket.receive_json()
            message = data.get("message", "")
            document_ids = data.get("document_ids", [])

            # Get user from token
            token = data.get("token", "")
            # In production, validate token and get user
            user_id = data.get("user_id", "")

            # Stream response
            async for chunk in rag_service.chat(
                user_id=user_id,
                query=message,
                document_ids=document_ids
            ):
                await websocket.send_text(chunk)

    except WebSocketDisconnect:
        pass
    except Exception as e:
        await websocket.send_json({"type": "error", "message": str(e)})
        await websocket.close()


@router.post("/summarize/{session_id}")
async def summarize(
    session_id: str,
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db)
):
    """Generate document summary."""
    user = await get_current_user(db, token)
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized")

    result = await db.execute(
        select(ChatSession).where(ChatSession.id == session_id, ChatSession.user_id == user.id)
    )
    session = result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    summary = await rag_service.summarize(str(user.id), session.document_ids)
    return summary


@router.post("/compare/{session_id}")
async def compare(
    session_id: str,
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db)
):
    """Compare documents in session."""
    user = await get_current_user(db, token)
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized")

    result = await db.execute(
        select(ChatSession).where(ChatSession.id == session_id, ChatSession.user_id == user.id)
    )
    session = result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    comparison = await rag_service.compare_documents(str(user.id), session.document_ids)
    return comparison


@router.post("/flashcards/{session_id}")
async def generate_flashcards(
    session_id: str,
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db)
):
    """Generate flashcards from documents."""
    user = await get_current_user(db, token)
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized")

    result = await db.execute(
        select(ChatSession).where(ChatSession.id == session_id, ChatSession.user_id == user.id)
    )
    session = result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    flashcards = await rag_service.generate_flashcards(str(user.id), session.document_ids)
    return {"flashcards": flashcards}


@router.post("/quiz/{session_id}")
async def generate_quiz(
    session_id: str,
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db)
):
    """Generate quiz from documents."""
    user = await get_current_user(db, token)
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized")

    result = await db.execute(
        select(ChatSession).where(ChatSession.id == session_id, ChatSession.user_id == user.id)
    )
    session = result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    quiz = await rag_service.generate_quiz(str(user.id), session.document_ids)
    return quiz
