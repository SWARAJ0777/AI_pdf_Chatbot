"""Documents router - upload, manage, and process PDFs."""
import os
import uuid
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, BackgroundTasks, WebSocket
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from pydantic import BaseModel
import structlog

from app.core.database import get_db
from app.core.auth import get_current_user, oauth2_scheme
from app.models.user import User
from app.models.document import Document, DocumentChunk
from app.config import get_settings
from app.services.pdf_processor import pdf_processor
from app.services.document_processor import document_processor
from app.services.vector_store import vector_service

router = APIRouter(prefix="/documents", tags=["Documents"])
settings = get_settings()
logger = structlog.get_logger()


class DocumentResponse(BaseModel):
    id: str
    filename: str
    original_filename: str
    file_size: int
    page_count: int
    status: str
    progress: int
    title: Optional[str]
    is_favorite: bool
    tags: List[str]
    created_at: str

    class Config:
        from_attributes = True


class DocumentListResponse(BaseModel):
    documents: List[DocumentResponse]
    total: int


@router.post("/upload", response_model=DocumentResponse)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db)
):
    """Upload and process a PDF document."""
    user = await get_current_user(db, token)
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized")

    # Validate file
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    file_size = 0
    content = await file.read()
    file_size = len(content)

    if file_size > settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"File too large. Max size: {settings.MAX_UPLOAD_SIZE_MB}MB")

    # Save file
    doc_id = uuid.uuid4()
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    file_path = os.path.join(settings.UPLOAD_DIR, f"{doc_id}.pdf")

    with open(file_path, "wb") as f:
        f.write(content)

    # Create document record
    document = Document(
        id=doc_id,
        user_id=user.id,
        filename=f"{doc_id}.pdf",
        original_filename=file.filename,
        file_path=file_path,
        file_size=file_size,
        status="processing",
        progress=0
    )
    db.add(document)
    await db.commit()
    await db.refresh(document)

    # Process in background
    background_tasks.add_task(process_document_task, str(doc_id), file_path, str(user.id))

    return document


async def process_document_task(document_id: str, file_path: str, user_id: str):
    """Background task to process document."""
    from app.core.database import AsyncSessionLocal

    async with AsyncSessionLocal() as db:
        try:
            # Get document
            result = await db.execute(select(Document).where(Document.id == document_id))
            document = result.scalar_one()

            # Process PDF
            extracted = await pdf_processor.process_pdf(file_path)
            document.page_count = extracted.total_pages
            document.title = extracted.title or document.original_filename
            document.author = extracted.author
            document.progress = 30
            await db.commit()

            # Chunk document
            chunks = await document_processor.process_document(file_path, document_id)
            document.progress = 60
            await db.commit()

            # Save chunks to DB
            for chunk_data in chunks:
                chunk = DocumentChunk(
                    document_id=document_id,
                    chunk_index=chunk_data["chunk_index"],
                    content=chunk_data["content"],
                    page_number=chunk_data["page_number"],
                    section_title=chunk_data.get("section_title"),
                    surrounding_text=chunk_data.get("surrounding_text")
                )
                db.add(chunk)

            await db.commit()
            document.progress = 80
            await db.commit()

            # Add to vector store
            await vector_service.add_documents(user_id, chunks)

            document.status = "completed"
            document.progress = 100
            await db.commit()

            logger.info("Document processed successfully", document_id=document_id)

        except Exception as e:
            logger.error("Document processing failed", document_id=document_id, error=str(e))
            result = await db.execute(select(Document).where(Document.id == document_id))
            document = result.scalar_one()
            document.status = "failed"
            document.error_message = str(e)
            await db.commit()


@router.get("/", response_model=DocumentListResponse)
async def list_documents(
    page: int = 1,
    limit: int = 20,
    status: Optional[str] = None,
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db)
):
    """List user's documents."""
    user = await get_current_user(db, token)
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized")

    query = select(Document).where(Document.user_id == user.id)
    if status:
        query = query.where(Document.status == status)

    query = query.order_by(Document.created_at.desc()).offset((page - 1) * limit).limit(limit)

    result = await db.execute(query)
    documents = result.scalars().all()

    total_result = await db.execute(
        select(func.count()).select_from(Document).where(Document.user_id == user.id)
    )
    total = total_result.scalar()

    return {"documents": documents, "total": total}


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: str,
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db)
):
    """Get a single document."""
    user = await get_current_user(db, token)
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized")

    result = await db.execute(
        select(Document).where(Document.id == document_id, Document.user_id == user.id)
    )
    document = result.scalar_one_or_none()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    return document


@router.get("/{document_id}/page/{page_number}")
async def get_page_image(
    document_id: str,
    page_number: int,
    zoom: float = 2.0,
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db)
):
    """Get a page as image."""
    user = await get_current_user(db, token)
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized")

    result = await db.execute(
        select(Document).where(Document.id == document_id, Document.user_id == user.id)
    )
    document = result.scalar_one_or_none()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    if page_number < 1 or page_number > document.page_count:
        raise HTTPException(status_code=400, detail="Invalid page number")

    img_bytes = pdf_processor.get_page_image(document.file_path, page_number, zoom)

    return StreamingResponse(
        iter([img_bytes]),
        media_type="image/png",
        headers={"Cache-Control": "max-age=3600"}
    )


@router.delete("/{document_id}")
async def delete_document(
    document_id: str,
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db)
):
    """Delete a document."""
    user = await get_current_user(db, token)
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized")

    result = await db.execute(
        select(Document).where(Document.id == document_id, Document.user_id == user.id)
    )
    document = result.scalar_one_or_none()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    # Delete from vector store
    await vector_service.delete_document(str(user.id), document_id)

    # Delete file
    if os.path.exists(document.file_path):
        os.remove(document.file_path)

    # Delete from DB (cascades to chunks)
    await db.delete(document)
    await db.commit()

    return {"message": "Document deleted successfully"}


@router.patch("/{document_id}/favorite")
async def toggle_favorite(
    document_id: str,
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db)
):
    """Toggle favorite status."""
    user = await get_current_user(db, token)
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized")

    result = await db.execute(
        select(Document).where(Document.id == document_id, Document.user_id == user.id)
    )
    document = result.scalar_one_or_none()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    document.is_favorite = not document.is_favorite
    await db.commit()

    return {"is_favorite": document.is_favorite}
