import base64
import os
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Dict, Any, Optional
from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Form, status
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select

from agents.base_agent import AgentExecutionError
from agents.master_agent import MasterAgent
from backend.database import Base, engine, get_db, ChatSession, ChatMessage
from schema.model_provider import ModelProvider
from state.states import CustomAgentState
from utils.common import get_db_uri

UPLOAD_DIR: str = "static/uploads"


def _build_agent_input(
    message_content: Optional[str],
    image_bytes: Optional[bytes] = None,
    content_type: Optional[str] = None,
) -> str | list[dict[str, Any]]:
    """Formats text and optional image bytes for MasterAgent."""
    text = message_content or "Identify this food."
    if not image_bytes:
        return text

    encoded_image = base64.b64encode(image_bytes).decode("utf-8")
    mime_type = content_type or "image/jpeg"
    return [
        {"type": "text", "text": text},
        {
            "type": "image_url",
            "image_url": {"url": f"data:{mime_type};base64,{encoded_image}"},
        },
    ]


# 1. Define the Async Lifespan Context Manager
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Handles application startup and shutdown events cleanly.
    """
    # Startup: Ensure upload directories exist and create tables
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    model_name = os.environ.get("MASTER_AGENT_MODEL", "gpt-4")
    model_provider = os.environ.get("MASTER_AGENT_MODEL_PROVIDER", "google_genai")

    async with AsyncPostgresSaver.from_conn_string(get_db_uri()) as checkpointer:
        await checkpointer.setup()
        app.state.master_agent = MasterAgent(
            model_name=model_name,
            model_provider=ModelProvider(model_provider),
            agent_config={
                "checkpointer": checkpointer,
                "state_schema": CustomAgentState,
            },
        )
        yield  # The application runs here while yielding control

    # Shutdown: Clean up connections or file streams if necessary
    await engine.dispose()

# 2. Pass the lifespan handler directly into FastAPI initialization
app = FastAPI(title="Agent Chhotu Backend", lifespan=lifespan)

# Mount static folder for serving uploaded images to your UI
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.post("/session/create", status_code=status.HTTP_201_CREATED)
async def create_session(user_id: str, db: AsyncSession = Depends(get_db)) -> Dict[str, str]:
    """Generates a unique session token tied to a specific User ID."""
    token: str = str(uuid.uuid4())
    new_session = ChatSession(session_token=token, user_id=user_id)
    db.add(new_session)
    await db.commit()
    return {"session_token": token, "user_id": user_id}

@app.post("/chat/send")
async def send_message(
    session_token: str = Form(...),
    message_content: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
    db: AsyncSession = Depends(get_db)
) -> Dict[str, Any]:
    """Processes incoming chat turns. Supports text, images, or both."""
    
    # 1. Validate Session
    result = await db.execute(select(ChatSession).where(ChatSession.session_token == session_token))
    chat_session: Optional[ChatSession] = result.scalar_one_or_none()
    if not chat_session:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Invalid session token.")

    if not message_content and not file:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cannot send an empty message.")

    # 2. Process Image Upload asynchronously if present
    saved_image_path: Optional[str] = None
    image_bytes: Optional[bytes] = None
    image_content_type: Optional[str] = None
    if file:
        file_extension: str = os.path.splitext(file.filename or "")[1]
        unique_filename: str = f"{uuid.uuid4()}{file_extension}"
        saved_image_path = os.path.join(UPLOAD_DIR, unique_filename)
        image_bytes = await file.read()
        image_content_type = file.content_type

        # Open and write the file payload
        with open(saved_image_path, "wb") as buffer:
            buffer.write(image_bytes)

    # 3. Store Human Message in database
    human_msg = ChatMessage(
        session_id=chat_session.id,
        sender="human",
        content=message_content,
        image_path=saved_image_path
    )
    db.add(human_msg)

    # 4. Agent Execution Window
    agent_input = _build_agent_input(message_content, image_bytes, image_content_type)
    try:
        ai_response_text: str = await app.state.master_agent.generate_response(
            agent_input,
            thread_id=session_token,
        )
    except AgentExecutionError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Agent failed to process request: {exc}",
        ) from exc

    # 5. Store AI Response in database
    ai_msg = ChatMessage(
        session_id=chat_session.id,
        sender="ai",
        content=ai_response_text,
        image_path=None
    )
    db.add(ai_msg)
    
    await db.commit()

    return {
        "human_message": {"content": message_content, "image": saved_image_path},
        "ai_response": {"content": ai_response_text}
    }

@app.get("/chat/history/{session_token}")
async def get_chat_history(session_token: str, db: AsyncSession = Depends(get_db)) -> list[Dict[str, Any]]:
    """Retrieves chronological message logs for a session."""
    query = (
        select(ChatMessage)
        .join(ChatSession)
        .where(ChatSession.session_token == session_token)
        .order_by(ChatMessage.timestamp.asc())
    )
    result = await db.execute(query)
    messages = result.scalars().all()
    
    return [
        {
            "sender": msg.sender,
            "content": msg.content,
            "image_url": f"/{msg.image_path}" if msg.image_path else None,
            "timestamp": msg.timestamp
        }
        for msg in messages
    ]


@app.get("/healthz", status_code=status.HTTP_200_OK)
async def healthz() -> Dict[str, str]:
    """Liveness probe confirming the FastAPI process is running."""
    return {"status": "ok"}


@app.get("/readyz", status_code=status.HTTP_200_OK)
async def readyz(db: AsyncSession = Depends(get_db)) -> Dict[str, str]:
    """Readiness probe verifying database connectivity and MasterAgent initialization."""
    try:
        await db.execute(text("SELECT 1"))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database is unavailable.",
        ) from exc

    if getattr(app.state, "master_agent", None) is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="MasterAgent is not initialized.",
        )

    return {"status": "ready"}