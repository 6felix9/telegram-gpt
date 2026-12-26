"""Thin facade preserving the public Database API, backed by focused
repositories that all share one ConnectionManager and one TTLCache."""
import logging

from cache import TTLCache

from .access_repository import AccessRepository
from .db_connection import ConnectionManager
from .image_repository import ImageRepository
from .message_repository import MessageRepository
from .schedule_repository import ScheduleRecord, ScheduleRepository
from .settings_repository import SettingsRepository
from .summary_audit_repository import SummaryAuditRepository

logger = logging.getLogger(__name__)


class Database:
    """Facade over MessageRepository, AccessRepository, SettingsRepository,
    and SummaryAuditRepository, preserving the pre-split public API."""

    def __init__(self, db_url: str):
        self._conn = ConnectionManager(db_url)
        self._cache = TTLCache(default_ttl=60.0)
        self._messages = MessageRepository(self._conn)
        self._access = AccessRepository(self._conn, self._cache)
        self._settings = SettingsRepository(self._conn, self._cache)
        self._summaries = SummaryAuditRepository(self._conn)
        self._images = ImageRepository(self._conn)
        self._schedules = ScheduleRepository(self._conn)

    def close(self):
        self._conn.close()

    # --- messages ------------------------------------------------------
    def add_message(self, *args, **kwargs) -> int:
        return self._messages.add_message(*args, **kwargs)

    def update_message_content(self, *args, **kwargs) -> bool:
        return self._messages.update_message_content(*args, **kwargs)

    def search_messages(self, *args, **kwargs) -> list[dict]:
        return self._messages.search_messages(*args, **kwargs)

    def get_stats(self, chat_id: str) -> dict:
        return self._messages.get_stats(chat_id)

    def delete_messages_older_than(self, days: int) -> int:
        return self._messages.delete_messages_older_than(days)

    # --- access ----------------------------------------------------------
    def grant_access(
        self, user_id: int, first_name: str | None = None, username: str | None = None
    ) -> bool:
        return self._access.grant_access(user_id, first_name=first_name, username=username)

    def revoke_access(self, user_id: int) -> bool:
        return self._access.revoke_access(user_id)

    def is_user_granted(self, user_id: int) -> bool:
        return self._access.is_user_granted(user_id)

    def get_granted_users(self) -> list:
        return self._access.get_granted_users()

    # --- settings ----------------------------------------------------------
    def get_personality_prompt(self, personality: str) -> str | None:
        return self._settings.get_personality_prompt(personality)

    def get_active_personality(self) -> str:
        return self._settings.get_active_personality()

    def set_active_personality(self, personality: str) -> None:
        return self._settings.set_active_personality(personality)

    def personality_exists(self, personality: str) -> bool:
        return self._settings.personality_exists(personality)

    def list_personalities(self) -> list[tuple[str, str]]:
        return self._settings.list_personalities()

    def init_active_model(self, default_model: str) -> None:
        return self._settings.init_active_model(default_model)

    def get_active_model(self) -> str:
        return self._settings.get_active_model()

    def set_active_model(self, model: str) -> None:
        return self._settings.set_active_model(model)

    def get_open_access(self):
        return self._settings.get_open_access()

    def set_open_access(self, enabled: bool, expires_at) -> None:
        return self._settings.set_open_access(enabled, expires_at)

    # --- summary audit ------------------------------------------------------
    def record_conversation_summary(self, *args, **kwargs) -> int:
        return self._summaries.record_conversation_summary(*args, **kwargs)

    # --- images -------------------------------------------------------------
    def save_image(self, *args, **kwargs) -> int:
        return self._images.save_image(*args, **kwargs)

    def get_image(self, *args, **kwargs):
        return self._images.get_image(*args, **kwargs)

    def get_image_by_message_id(self, *args, **kwargs):
        return self._images.get_image_by_message_id(*args, **kwargs)

    def delete_images_older_than(self, days: int) -> int:
        return self._images.delete_images_older_than(days)

    # --- schedules -----------------------------------------------------
    def add_schedule(self, *args, **kwargs) -> int:
        return self._schedules.add_schedule(*args, **kwargs)

    def list_schedules(self, *args, **kwargs) -> list[ScheduleRecord]:
        return self._schedules.list_schedules(*args, **kwargs)

    def count_schedules(self, *args, **kwargs) -> int:
        return self._schedules.count_schedules(*args, **kwargs)

    def find_duplicate_schedule(self, *args, **kwargs) -> int | None:
        return self._schedules.find_duplicate_schedule(*args, **kwargs)

    def delete_schedule(self, *args, **kwargs) -> ScheduleRecord | None:
        return self._schedules.delete_schedule(*args, **kwargs)

    def due_schedules(self, *args, **kwargs) -> list[ScheduleRecord]:
        return self._schedules.due_schedules(*args, **kwargs)

    def mark_schedule_fired(self, *args, **kwargs) -> None:
        return self._schedules.mark_schedule_fired(*args, **kwargs)

    def record_schedule_failure(self, *args, **kwargs) -> None:
        return self._schedules.record_schedule_failure(*args, **kwargs)

    def delete_schedule_by_id(self, *args, **kwargs) -> None:
        return self._schedules.delete_by_id(*args, **kwargs)
