from datetime import datetime, timezone
from typing import List, Optional, Dict, Any, Union
from uuid import UUID
from pydantic import BaseModel, Field, HttpUrl


def get_utc_now() -> datetime:
    return datetime.now(timezone.utc)


class SourceCitation(BaseModel):
    title: str = Field(..., description="Document or section title")
    url: str = Field(..., description="Canonical source URL")
    similarity: Optional[float] = Field(None, description="Cosine similarity score (0.0 - 1.0)")


class ChatRequest(BaseModel):
    session_id: Optional[UUID] = Field(
        default=None,
        description="Active chat session UUID. If omitted or not found, a new session is generated automatically."
    )
    message: str = Field(
        ...,
        min_length=1,
        max_length=1500,
        description="User question or statement (max 1500 characters)."
    )
    visitor_id: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Optional client-side visitor or cookie identifier for analytics."
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "session_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
                "message": "What are your pricing plans?",
                "visitor_id": "anon_vis_9021"
            }
        }
    }


class FAQItem(BaseModel):
    question: str = Field(..., min_length=3, description="Frequently asked question")
    answer: str = Field(..., min_length=5, description="Factual, definitive answer")
    url: Optional[str] = Field(default="https://acmecloud.ai/faq", description="Associated link for citations")
    title: Optional[str] = Field(default="Frequently Asked Questions", description="Section or document title")


class IngestRequest(BaseModel):
    urls: List[HttpUrl] = Field(
        default_factory=list,
        description="List of public documentation or marketing web page URLs to scrape and ingest."
    )
    faqs: List[FAQItem] = Field(
        default_factory=list,
        description="List of structured Question-Answer pairs to embed into the knowledge base."
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "urls": ["https://fastapi.tiangolo.com/tutorial/first-steps/"],
                "faqs": [
                    {
                        "question": "What is the refund policy?",
                        "answer": "We offer a 14-day no-questions-asked money-back guarantee for all self-serve plans.",
                        "url": "https://acmecloud.ai/refund-policy",
                        "title": "Refund Policy"
                    }
                ]
            }
        }
    }


class IngestResponse(BaseModel):
    status: str = Field(default="success")
    chunks_indexed: int = Field(..., description="Total text chunks embedded and saved to Supabase pgvector")
    urls_processed: int = Field(..., description="Count of URLs successfully fetched and indexed")
    faqs_processed: int = Field(..., description="Count of FAQs converted to chunks and indexed")
    timestamp: datetime = Field(default_factory=get_utc_now)


class MessageResponse(BaseModel):
    id: int = Field(..., description="Message database ID")
    role: str = Field(..., description="'user', 'assistant', or 'system'")
    content: str = Field(..., description="Message body text")
    sources: List[SourceCitation] = Field(default_factory=list, description="Referenced sources for citations")
    tokens_used: int = Field(default=0, description="Total OpenAI tokens consumed (prompt + completion)")
    latency_ms: int = Field(default=0, description="Response generation time in milliseconds")
    created_at: Union[datetime, str] = Field(..., description="Creation timestamp")


class SessionHistoryResponse(BaseModel):
    session_id: UUID = Field(..., description="Chat session UUID")
    visitor_id: Optional[str] = Field(None, description="Visitor identifier")
    created_at: Union[datetime, str] = Field(default_factory=get_utc_now, description="Session creation time")
    messages: List[MessageResponse] = Field(default_factory=list, description="Chronological conversation turns")


class HealthResponse(BaseModel):
    status: str = Field(default="healthy")
    version: str = Field(default="1.0.0")
    database_connected: bool = Field(..., description="True if Supabase connection is active")
    llm_connected: bool = Field(..., description="True if OpenAI API key is verified")
    vector_store: str = Field(default="supabase-pgvector")
    timestamp: datetime = Field(default_factory=get_utc_now)
