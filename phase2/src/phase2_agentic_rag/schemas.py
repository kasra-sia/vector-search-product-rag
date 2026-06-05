from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    type: Literal["text", "image"]
    content: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    chat_id: str = Field(..., min_length=1)
    messages: List[ChatMessage] = Field(..., min_length=1)


class ChatResponse(BaseModel):
    message: Optional[str] = None
    base_random_keys: Optional[List[str]] = None
    member_random_keys: Optional[List[str]] = None

