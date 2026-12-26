"""Message audit-log persistence: inserts, token-budget reads, and stats."""
import logging
from datetime import datetime

from psycopg2.extras import RealDictCursor

from .db_connection import ConnectionManager

logger = logging.getLogger(__name__)


class MessageRepository:
    """CRUD for the `messages` audit table."""

    def __init__(self, conn: ConnectionManager):
        self._conn = conn

    def add_message(
        self,
        chat_id: str,
        role: str,
        content: str,
        user_id: int | None = None,
        message_id: int | None = None,
        token_count: int = 0,
        sender_name: str | None = None,
        sender_username: str | None = None,
        is_group_chat: bool = False,
    ) -> int:
        """Add a message to the database with atomic transaction."""
        try:
            chat_id = str(chat_id)
            timestamp = datetime.utcnow()

            with self._conn.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO messages
                        (chat_id, role, content, timestamp, user_id, message_id, token_count,
                         sender_name, sender_username, is_group_chat)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        RETURNING id
                        """,
                        (chat_id, role, content, timestamp, user_id, message_id, token_count,
                         sender_name, sender_username, is_group_chat),
                    )
                    msg_id = cur.fetchone()[0]

            logger.debug(
                f"Added message {msg_id} for chat {chat_id}: "
                f"{role} ({token_count} tokens)"
            )
            return msg_id

        except Exception as e:
            logger.error(f"Failed to add message: {e}", exc_info=True)
            raise

    def update_message_content(
        self,
        chat_id: str,
        message_id: int,
        content: str,
        token_count: int = 0,
    ) -> bool:
        """Rewrite a stored user message's content in place, keyed by its Telegram
        message id. Used to backfill an image row's `[image #N] <summary>` marker
        once the image id exists, so the audit log mirrors the checkpoint.

        Returns True when a row was updated, False when nothing matched.
        """
        try:
            chat_id = str(chat_id)

            with self._conn.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE messages
                        SET content = %s, token_count = %s
                        WHERE chat_id = %s AND message_id = %s AND role = 'user'
                        """,
                        (content, token_count, chat_id, message_id),
                    )
                    updated = cur.rowcount > 0

            if not updated:
                logger.warning(
                    f"No message row to update for chat {chat_id} "
                    f"message_id {message_id}"
                )
            return updated

        except Exception as e:
            logger.error(f"Failed to update message content: {e}", exc_info=True)
            raise

    def get_stats(self, chat_id: str) -> dict:
        """Return statistics for monitoring."""
        try:
            chat_id = str(chat_id)

            with self._conn.connection() as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    cur.execute(
                        """
                        SELECT
                            COUNT(*) as total_messages,
                            COALESCE(SUM(token_count), 0) as total_tokens,
                            MIN(timestamp) as first_message,
                            MAX(timestamp) as last_message
                        FROM messages
                        WHERE chat_id = %s
                        """,
                        (chat_id,),
                    )
                    row = cur.fetchone()

                    first_message = row["first_message"]
                    last_message = row["last_message"]
                    return {
                        "total_messages": row["total_messages"] or 0,
                        "total_tokens": row["total_tokens"] or 0,
                        "first_message": first_message.isoformat() if first_message else "N/A",
                        "last_message": last_message.isoformat() if last_message else "N/A",
                    }

        except Exception as e:
            logger.error(f"Failed to get stats: {e}", exc_info=True)
            return {
                "total_messages": 0,
                "total_tokens": 0,
                "first_message": "N/A",
                "last_message": "N/A",
            }

    def search_messages(
        self,
        chat_id: str,
        query: str,
        since: datetime | None = None,
        before: datetime | None = None,
        exclude_id: int | None = None,
        limit: int = 10,
    ) -> list[dict]:
        """Full-text search of one chat's messages, best match first.

        A message matching any query word is eligible. `since` (inclusive) and
        `before` (exclusive) are naive UTC, like the stored timestamps.
        `exclude_id` omits one row, normally the message asking the question.
        """
        filters = ""
        params: list[object] = [query, str(chat_id), exclude_id]
        if since is not None:
            filters += " AND timestamp >= %s"
            params.append(since)
        if before is not None:
            filters += " AND timestamp < %s"
            params.append(before)
        params.append(limit)

        with self._conn.connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                # plainto_tsquery ANDs the words; swapping in OR lets partial
                # matches through and leaves ts_rank to order them.
                cur.execute(
                    f"""
                    SELECT role, content, timestamp, sender_name
                    FROM messages,
                         (SELECT replace(plainto_tsquery('english', %s)::text,
                                         ' & ', ' | ')::tsquery AS tsq) AS search
                    WHERE chat_id = %s
                      AND id IS DISTINCT FROM %s
                      AND to_tsvector('english', content) @@ search.tsq{filters}
                    ORDER BY ts_rank(to_tsvector('english', content), search.tsq) DESC,
                             timestamp DESC, id DESC
                    LIMIT %s
                    """,
                    params,
                )
                return [dict(row) for row in cur.fetchall()]

    def delete_messages_older_than(self, days: int) -> int:
        """Delete `messages` rows older than `days`, across all chats.
        Returns the number of rows deleted.
        """
        try:
            with self._conn.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "DELETE FROM messages WHERE timestamp < NOW() - %s * INTERVAL '1 day'",
                        (days,),
                    )
                    deleted = cur.rowcount

            logger.info(f"Deleted {deleted} messages older than {days} days")
            return deleted

        except Exception as e:
            logger.error(f"Failed to delete old messages: {e}", exc_info=True)
            raise
