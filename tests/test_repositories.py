"""Repository characterization tests: SQL executed, params, and cache
invalidation timing, using a fake connection double instead of a live DB."""
from contextlib import contextmanager
from datetime import datetime, timedelta

from cache import MISSING, TTLCache
from database.access_repository import AccessRepository
from database.db_connection import ConnectionManager
from database.image_repository import ImageRecord, ImageRepository
from database.message_repository import MessageRepository
from database.schedule_repository import ScheduleRecord, ScheduleRepository
from database.settings_repository import SettingsRepository


class _FakeCursor:
    def __init__(self, conn):
        self._conn = conn

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, sql, params=None):
        self._conn.executed.append((" ".join(sql.split()), params))

    def fetchone(self):
        return self._conn.results.pop(0) if self._conn.results else None

    def fetchall(self):
        return self._conn.results.pop(0) if self._conn.results else []

    @property
    def rowcount(self):
        return self._conn.rowcount


class _FakeConn:
    def __init__(self, results=None, rowcount=0):
        self.executed = []
        self.results = list(results or [])
        self.rowcount = rowcount
        self.closed = False

    def cursor(self, cursor_factory=None):
        return _FakeCursor(self)

    def commit(self):
        pass

    def rollback(self):
        pass


def _fake_manager(results=None, rowcount=0):
    manager = ConnectionManager.__new__(ConnectionManager)
    conn = _FakeConn(results=results, rowcount=rowcount)

    @contextmanager
    def fake_connection():
        yield conn

    manager.connection = fake_connection
    return manager, conn


# --- MessageRepository ---------------------------------------------------

def test_add_message_inserts_with_expected_params():
    manager, conn = _fake_manager(results=[(42,)])
    repo = MessageRepository(manager)
    msg_id = repo.add_message(
        chat_id=123, role="user", content="hi", user_id=7, message_id=1,
        token_count=3, sender_name="Alice", sender_username="alice",
        is_group_chat=True,
    )
    assert msg_id == 42
    sql, params = conn.executed[0]
    assert "INSERT INTO messages" in sql
    assert params[0] == "123"
    assert params[1] == "user"
    assert params[2] == "hi"


def test_get_stats_returns_na_when_no_messages():
    manager, conn = _fake_manager(results=[{
        "total_messages": 0, "total_tokens": 0,
        "first_message": None, "last_message": None,
    }])
    repo = MessageRepository(manager)
    stats = repo.get_stats("123")
    assert stats == {
        "total_messages": 0, "total_tokens": 0,
        "first_message": "N/A", "last_message": "N/A",
    }


def test_get_stats_returns_zeroed_dict_on_query_failure():
    manager = ConnectionManager.__new__(ConnectionManager)

    @contextmanager
    def broken_connection():
        raise RuntimeError("db down")
        yield  # pragma: no cover

    manager.connection = broken_connection
    repo = MessageRepository(manager)
    stats = repo.get_stats("123")
    assert stats["total_messages"] == 0
    assert stats["first_message"] == "N/A"


def test_update_message_content_rewrites_row_scoped_to_chat_and_message():
    manager, conn = _fake_manager(rowcount=1)
    repo = MessageRepository(manager)

    updated = repo.update_message_content(
        chat_id=123, message_id=9,
        content="[image #77] pets — A tabby cat.", token_count=11,
    )

    assert updated is True
    sql, params = conn.executed[0]
    assert "UPDATE messages" in sql
    assert params == ("[image #77] pets — A tabby cat.", 11, "123", 9)


def test_update_message_content_returns_false_when_no_row_matched():
    manager, _ = _fake_manager(rowcount=0)
    repo = MessageRepository(manager)

    assert repo.update_message_content(
        chat_id=123, message_id=404, content="[image #1] x", token_count=3,
    ) is False


# --- AccessRepository ------------------------------------------------------

def test_is_user_granted_caches_result_and_skips_second_query():
    manager, conn = _fake_manager(results=[("55",)])
    repo = AccessRepository(manager, TTLCache(default_ttl=60.0))
    first = repo.is_user_granted(55)
    second = repo.is_user_granted(55)
    assert first is True
    assert second is True
    assert len(conn.executed) == 1


def test_grant_access_invalidates_granted_cache():
    manager, conn = _fake_manager(results=[None])
    cache = TTLCache(default_ttl=60.0)
    cache.set("granted:99", False, ttl=120.0)
    repo = AccessRepository(manager, cache)
    was_granted = repo.grant_access(99, first_name="Bob", username="bob")
    assert was_granted is True
    assert cache.get("granted:99") is MISSING


# --- SettingsRepository -----------------------------------------------------

def test_set_active_personality_invalidates_related_cache_entries():
    manager, conn = _fake_manager()
    cache = TTLCache(default_ttl=60.0)
    cache.set("active_personality", "old", ttl=60.0)
    cache.set("personality_prompt:old", "prompt text", ttl=300.0)
    repo = SettingsRepository(manager, cache)
    repo.set_active_personality("villain")
    assert cache.get("active_personality") is MISSING
    assert cache.get("personality_prompt:old") is MISSING


def test_get_active_model_returns_default_when_no_row():
    manager, conn = _fake_manager(results=[None])
    repo = SettingsRepository(manager, TTLCache(default_ttl=60.0))
    assert repo.get_active_model() == "gpt-5.4-mini"


def test_get_open_access_returns_disabled_when_no_row():
    manager, conn = _fake_manager(results=[None])
    repo = SettingsRepository(manager, TTLCache(default_ttl=60.0))
    assert repo.get_open_access() == (False, None)


def test_get_open_access_returns_enabled_state_when_not_expired():
    future = datetime.utcnow() + timedelta(hours=1)
    manager, conn = _fake_manager(results=[{"enabled": True, "expires_at": future}])
    repo = SettingsRepository(manager, TTLCache(default_ttl=60.0))
    assert repo.get_open_access() == (True, future)


def test_get_open_access_returns_disabled_once_expiry_has_passed():
    past = datetime.utcnow() - timedelta(seconds=1)
    manager, conn = _fake_manager(results=[{"enabled": True, "expires_at": past}])
    repo = SettingsRepository(manager, TTLCache(default_ttl=60.0))
    enabled, _expires_at = repo.get_open_access()
    assert enabled is False


def test_get_open_access_caches_result_and_skips_second_query():
    manager, conn = _fake_manager(results=[{"enabled": True, "expires_at": None}])
    repo = SettingsRepository(manager, TTLCache(default_ttl=60.0))
    first = repo.get_open_access()
    second = repo.get_open_access()
    assert first == (True, None)
    assert second == (True, None)
    assert len(conn.executed) == 1


def test_set_open_access_upserts_and_invalidates_cache():
    manager, conn = _fake_manager()
    cache = TTLCache(default_ttl=60.0)
    cache.set("open_access", (True, None), ttl=30.0)
    repo = SettingsRepository(manager, cache)
    expires_at = datetime.utcnow() + timedelta(hours=4)
    repo.set_open_access(True, expires_at)
    sql, params = conn.executed[0]
    assert "INSERT INTO open_access" in sql
    assert params[0] is True
    assert params[1] == expires_at
    assert cache.get("open_access") is MISSING


def test_list_personalities_truncates_long_prompt_preview():
    long_prompt = "x" * 150
    manager, conn = _fake_manager(results=[[
        {"personality": "villain", "prompt": long_prompt},
        {"personality": "normal", "prompt": "short"},
    ]])
    repo = SettingsRepository(manager, TTLCache(default_ttl=60.0))
    personalities = repo.list_personalities()
    assert personalities[0] == ("villain", "x" * 100 + "...")
    assert personalities[1] == ("normal", "short")


# --- ImageRepository --------------------------------------------------------

def test_save_image_inserts_and_returns_id():
    manager, conn = _fake_manager(results=[(42,)])
    repo = ImageRepository(manager)
    new_id = repo.save_image(
        chat_id="123", message_id=7, mime_type="image/jpeg",
        caption="a cat", summary="A tabby cat on a sofa.", image_bytes=b"\x00\x01",
    )
    assert new_id == 42
    sql, params = conn.executed[-1]
    assert "INSERT INTO images" in sql
    assert params == ("123", 7, "image/jpeg", "a cat", "A tabby cat on a sofa.", b"\x00\x01")


def test_get_image_returns_record_when_found():
    manager, conn = _fake_manager(
        results=[(42, "123", 7, "image/jpeg", "a cat", "summary", b"\x00\x01")])
    repo = ImageRepository(manager)
    record = repo.get_image("123", 42)
    assert isinstance(record, ImageRecord)
    assert record.id == 42
    assert record.chat_id == "123"
    assert record.mime_type == "image/jpeg"
    assert record.caption == "a cat"
    assert record.summary == "summary"
    assert record.image_bytes == b"\x00\x01"
    sql, params = conn.executed[-1]
    assert "SELECT" in sql and "FROM images" in sql
    assert params == (42, "123")


def test_get_image_returns_none_when_missing_or_other_chat():
    manager, conn = _fake_manager(results=[None])
    repo = ImageRepository(manager)
    assert repo.get_image("123", 999) is None


def test_get_image_by_message_id_returns_latest_scoped_record():
    manager, conn = _fake_manager(
        results=[(9, "123", 88, "image/jpeg", None, "noodles", b"\x00\x01")])
    repo = ImageRepository(manager)
    record = repo.get_image_by_message_id("123", 88)
    assert isinstance(record, ImageRecord)
    assert record.id == 9
    assert record.summary == "noodles"
    sql, params = conn.executed[-1]
    assert "FROM images" in sql and "message_id = %s" in sql
    assert "ORDER BY id DESC" in sql
    assert params == ("123", 88)


def test_get_image_by_message_id_returns_none_when_missing():
    manager, conn = _fake_manager(results=[None])
    repo = ImageRepository(manager)
    assert repo.get_image_by_message_id("123", 404) is None


def test_delete_images_older_than_deletes_globally_and_returns_count():
    manager, conn = _fake_manager(rowcount=5)
    repo = ImageRepository(manager)
    assert repo.delete_images_older_than(30) == 5
    sql, params = conn.executed[-1]
    assert "DELETE FROM images" in sql
    assert "created_at < NOW() - %s * INTERVAL '1 day'" in sql
    # No chat scoping: retention is global, unlike every read on this table.
    assert "chat_id" not in sql
    assert params == (30,)


# --- ScheduleRepository --------------------------------------------------

def _schedule_row(**overrides):
    row = {
        "id": 7, "chat_id": "123", "prompt": "Post a good morning message.",
        "label": "every day at 8:00am", "cron": "0 8 * * *",
        "next_run_at": datetime(2026, 9, 22, 0, 0), "enabled": True,
        "created_by": 55, "last_run_at": None, "consecutive_failures": 0,
    }
    row.update(overrides)
    return row


def test_add_schedule_inserts_and_returns_id():
    manager, conn = _fake_manager(results=[(7,)])
    repo = ScheduleRepository(manager)
    new_id = repo.add_schedule(
        chat_id=123, prompt="Post a good morning message.",
        label="every day at 8:00am", cron="0 8 * * *",
        next_run_at=datetime(2026, 9, 22, 0, 0), created_by=55,
    )
    assert new_id == 7
    sql, params = conn.executed[0]
    assert "INSERT INTO scheduled_prompts" in sql
    assert params[0] == "123"  # chat_id coerced to str


def test_list_schedules_is_scoped_to_the_chat():
    manager, conn = _fake_manager(results=[[_schedule_row()]])
    repo = ScheduleRepository(manager)
    records = repo.list_schedules("123")
    assert [r.id for r in records] == [7]
    assert records[0].label == "every day at 8:00am"
    sql, params = conn.executed[0]
    assert "WHERE chat_id = %s" in sql
    assert params == ("123",)


def test_find_duplicate_schedule_returns_existing_id():
    manager, conn = _fake_manager(results=[(7,)])
    repo = ScheduleRepository(manager)
    assert repo.find_duplicate_schedule(
        "123", "0 8 * * *", "Post it.", datetime(2026, 9, 22, 0, 0)) == 7


def test_find_duplicate_schedule_returns_none_when_absent():
    manager, _ = _fake_manager(results=[])
    repo = ScheduleRepository(manager)
    assert repo.find_duplicate_schedule(
        "123", "0 8 * * *", "Post it.", datetime(2026, 9, 22, 0, 0)) is None


def test_delete_schedule_returns_the_deleted_record_scoped_to_chat():
    manager, conn = _fake_manager(results=[_schedule_row()])
    repo = ScheduleRepository(manager)
    record = repo.delete_schedule("123", 7)
    assert record is not None and record.id == 7
    sql, params = conn.executed[0]
    assert "DELETE FROM scheduled_prompts" in sql
    assert params == ("123", 7)


def test_delete_schedule_returns_none_for_another_chats_id():
    manager, _ = _fake_manager(results=[])
    repo = ScheduleRepository(manager)
    assert repo.delete_schedule("999", 7) is None


def test_due_schedules_selects_enabled_rows_at_or_before_now():
    manager, conn = _fake_manager(results=[[_schedule_row()]])
    repo = ScheduleRepository(manager)
    now = datetime(2026, 9, 22, 0, 0)
    assert len(repo.due_schedules(now)) == 1
    sql, params = conn.executed[0]
    assert "enabled = TRUE" in sql
    assert "next_run_at <= %s" in sql
    assert params == (now,)


def test_record_schedule_failure_disables_when_asked():
    manager, conn = _fake_manager()
    repo = ScheduleRepository(manager)
    repo.record_schedule_failure(7, datetime(2026, 9, 23, 0, 0), disable=True)
    sql, _ = conn.executed[0]
    assert "enabled = FALSE" in sql


def test_find_duplicate_schedule_matches_a_recurring_schedule_on_cron():
    manager, conn = _fake_manager(results=[(7,)])
    repo = ScheduleRepository(manager)
    assert repo.find_duplicate_schedule(
        "123", "0 8 * * *", "Post it.", datetime(2026, 9, 22, 0, 0)) == 7
    sql, params = conn.executed[0]
    assert "cron = %s" in sql
    assert "next_run_at" not in sql  # a recurring match ignores the next firing
    assert params == ("123", "0 8 * * *", "Post it.")


def test_find_duplicate_schedule_matches_a_one_shot_on_its_time_too():
    """Same prompt at 09:00 and 17:00 is two schedules, not a duplicate."""
    manager, conn = _fake_manager(results=[])
    repo = ScheduleRepository(manager)
    when = datetime(2026, 9, 22, 9, 0)
    assert repo.find_duplicate_schedule("123", None, "Take medicine.", when) is None
    sql, params = conn.executed[0]
    assert "cron IS NULL" in sql
    assert "next_run_at = %s" in sql
    assert params == ("123", "Take medicine.", when)


def test_search_messages_is_parameterised_and_chat_scoped():
    manager, conn = _fake_manager(results=[[]])
    repo = MessageRepository(manager)

    assert repo.search_messages(123, "x'; DROP TABLE messages; --", exclude_id=5) == []

    sql, params = conn.executed[0]
    assert "WHERE chat_id = %s" in sql
    assert "DROP TABLE" not in sql
    assert "timestamp >=" not in sql and "timestamp <" not in sql
    assert params == ["x'; DROP TABLE messages; --", "123", 5, 10]


def test_search_messages_adds_date_bounds():
    manager, conn = _fake_manager(results=[[{"content": "hi"}]])
    repo = MessageRepository(manager)
    since, before = datetime(2026, 1, 1), datetime(2026, 2, 1)

    rows = repo.search_messages("1", "hi", since=since, before=before, limit=3)

    assert rows == [{"content": "hi"}]
    sql, params = conn.executed[0]
    assert "timestamp >= %s" in sql and "timestamp < %s" in sql
    assert params == ["hi", "1", None, since, before, 3]
