"""Dashboard and analytics router."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, desc
from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime, timedelta

from app.core.database import get_db
from app.core.auth import get_current_user, oauth2_scheme
from app.models.user import User
from app.models.document import Document, ChatSession, ChatMessage

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


class DashboardStats(BaseModel):
    total_documents: int
    total_chat_sessions: int
    total_messages: int
    storage_used_mb: float
    recent_documents: List[dict]
    recent_chats: List[dict]
    upload_history: List[dict]
    daily_usage: List[dict]


class UsageAnalytics(BaseModel):
    date: str
    queries: int
    uploads: int
    tokens_used: int


@router.get("/stats")
async def get_dashboard_stats(
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db)
):
    """Get dashboard statistics."""
    user = await get_current_user(db, token)
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized")

    # Document stats
    doc_result = await db.execute(
        select(func.count()).select_from(Document).where(Document.user_id == user.id)
    )
    total_docs = doc_result.scalar()

    storage_result = await db.execute(
        select(func.sum(Document.file_size)).where(Document.user_id == user.id)
    )
    storage_bytes = storage_result.scalar() or 0

    # Chat stats
    session_result = await db.execute(
        select(func.count()).select_from(ChatSession).where(ChatSession.user_id == user.id)
    )
    total_sessions = session_result.scalar()

    msg_result = await db.execute(
        select(func.count()).select_from(ChatMessage)
        .join(ChatSession)
        .where(ChatSession.user_id == user.id)
    )
    total_messages = msg_result.scalar()

    # Recent documents
    recent_docs_result = await db.execute(
        select(Document)
        .where(Document.user_id == user.id)
        .order_by(desc(Document.created_at))
        .limit(5)
    )
    recent_docs = recent_docs_result.scalars().all()

    # Recent chats
    recent_chats_result = await db.execute(
        select(ChatSession)
        .where(ChatSession.user_id == user.id)
        .order_by(desc(ChatSession.updated_at))
        .limit(5)
    )
    recent_chats = recent_chats_result.scalars().all()

    # Upload history (last 30 days)
    thirty_days_ago = datetime.utcnow() - timedelta(days=30)
    upload_history_result = await db.execute(
        select(
            func.date(Document.created_at).label("date"),
            func.count().label("count"),
            func.sum(Document.file_size).label("size")
        )
        .where(Document.user_id == user.id, Document.created_at >= thirty_days_ago)
        .group_by(func.date(Document.created_at))
        .order_by(func.date(Document.created_at))
    )
    upload_history = [
        {"date": str(row.date), "count": row.count, "size_mb": round((row.size or 0) / (1024*1024), 2)}
        for row in upload_history_result.all()
    ]

    return {
        "total_documents": total_docs,
        "total_chat_sessions": total_sessions,
        "total_messages": total_messages,
        "storage_used_mb": round(storage_bytes / (1024 * 1024), 2),
        "recent_documents": [
            {
                "id": str(d.id),
                "filename": d.original_filename,
                "status": d.status,
                "page_count": d.page_count,
                "created_at": d.created_at.isoformat()
            }
            for d in recent_docs
        ],
        "recent_chats": [
            {
                "id": str(c.id),
                "title": c.title,
                "document_count": len(c.document_ids),
                "updated_at": c.updated_at.isoformat()
            }
            for c in recent_chats
        ],
        "upload_history": upload_history,
        "daily_usage": upload_history  # Simplified
    }


@router.get("/usage")
async def get_usage_analytics(
    days: int = 30,
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db)
):
    """Get AI usage analytics."""
    user = await get_current_user(db, token)
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized")

    start_date = datetime.utcnow() - timedelta(days=days)

    result = await db.execute(
        select(
            func.date(ChatMessage.created_at).label("date"),
            func.count().label("queries"),
            func.sum(ChatMessage.tokens_used).label("tokens")
        )
        .join(ChatSession)
        .where(
            ChatSession.user_id == user.id,
            ChatMessage.role == "assistant",
            ChatMessage.created_at >= start_date
        )
        .group_by(func.date(ChatMessage.created_at))
        .order_by(func.date(ChatMessage.created_at))
    )

    return [
        {
            "date": str(row.date),
            "queries": row.queries,
            "tokens_used": row.tokens or 0
        }
        for row in result.all()
    ]
