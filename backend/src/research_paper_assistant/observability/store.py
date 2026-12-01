"""Persist request records and feedback in the application database."""

from collections.abc import Sequence
from datetime import datetime
from uuid import uuid4

from sqlalchemy import func, select

from research_paper_assistant.db import Database
from research_paper_assistant.models import FeedbackEntry, RequestRecord


class RequestStore:
    def __init__(self, database: Database) -> None:
        self.database = database

    async def save_record(self, record: RequestRecord) -> None:
        async with self.database.session() as session:
            session.add(record)
            await session.commit()

    async def get_record(self, request_id: str) -> RequestRecord | None:
        async with self.database.session() as session:
            return await session.get(RequestRecord, request_id)

    async def recent_records(
        self, limit: int = 50, since: datetime | None = None
    ) -> Sequence[RequestRecord]:
        query = select(RequestRecord).order_by(RequestRecord.created_at.desc()).limit(limit)
        if since is not None:
            query = query.where(RequestRecord.created_at >= since)
        async with self.database.session() as session:
            return (await session.scalars(query)).all()

    async def feedback_counts(self, request_ids: Sequence[str]) -> dict[str, tuple[int, int]]:
        """(thumbs up, thumbs down) per request, counting every target."""

        if not request_ids:
            return {}
        query = (
            select(FeedbackEntry.request_id, FeedbackEntry.rating, func.count())
            .where(FeedbackEntry.request_id.in_(list(request_ids)))
            .group_by(FeedbackEntry.request_id, FeedbackEntry.rating)
        )
        counts: dict[str, tuple[int, int]] = {}
        async with self.database.session() as session:
            for request_id, rating, count in await session.execute(query):
                up, down = counts.get(request_id, (0, 0))
                counts[request_id] = (up + count, down) if rating > 0 else (up, down + count)
        return counts

    async def upsert_feedback(
        self,
        *,
        request_id: str,
        target: str,
        target_key: str,
        claim_text: str,
        rating: int,
        comment: str | None,
    ) -> FeedbackEntry:
        async with self.database.session() as session:
            entry = await session.scalar(
                select(FeedbackEntry).where(
                    FeedbackEntry.request_id == request_id,
                    FeedbackEntry.target == target,
                    FeedbackEntry.target_key == target_key,
                )
            )
            if entry is None:
                entry = FeedbackEntry(
                    id=str(uuid4()),
                    request_id=request_id,
                    target=target,
                    target_key=target_key,
                )
                session.add(entry)
            entry.claim_text = claim_text
            entry.rating = rating
            entry.comment = comment
            entry.sent_to_langfuse = False
            await session.commit()
            await session.refresh(entry)
            return entry

    async def mark_sent(self, feedback_id: str) -> None:
        async with self.database.session() as session:
            entry = await session.get(FeedbackEntry, feedback_id)
            if entry is not None:
                entry.sent_to_langfuse = True
                await session.commit()

    async def feedback_with_records(
        self, limit: int = 1000
    ) -> Sequence[tuple[FeedbackEntry, RequestRecord]]:
        query = (
            select(FeedbackEntry, RequestRecord)
            .join(RequestRecord, FeedbackEntry.request_id == RequestRecord.id)
            .order_by(FeedbackEntry.created_at)
            .limit(limit)
        )
        async with self.database.session() as session:
            return [(entry, record) for entry, record in (await session.execute(query)).all()]
