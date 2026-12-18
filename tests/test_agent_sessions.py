from adl_smart_search.agent import sessions


def _msg(role: str, content: str, **extra):
    return {"role": role, "content": content, **extra}


def test_legacy_single_chat_is_migrated_to_history():
    state = {
        sessions.LEGACY_MESSAGES_KEY: [
            _msg("user", "Какой архетип для температуры тела?"),
            _msg("assistant", "body_temperature", sources=[{"kind": "archetype"}]),
        ]
    }

    active = sessions.ensure_agent_chats(state)

    chats = sessions.get_chats(state)
    assert len(chats) == 1
    assert active == chats[0]["id"]
    assert chats[0]["title"] == "Какой архетип для температуры тела?"
    assert chats[0]["messages"][1]["sources"] == [{"kind": "archetype"}]
    assert sessions.get_active_messages(state) == chats[0]["messages"]
    assert sessions.LEGACY_MESSAGES_KEY not in state


def test_title_is_cleaned_and_truncated():
    long_question = "  Очень   длинный вопрос " + "про архетипы " * 10
    chat = sessions.make_chat([_msg("user", long_question), _msg("assistant", "ok")])

    assert len(chat["title"]) == sessions.CHAT_TITLE_MAX_LEN
    assert chat["title"].endswith("…")
    assert "  " not in chat["title"]
    assert sessions.make_chat([])["title"] == sessions.DEFAULT_CHAT_TITLE


def test_save_messages_creates_chat_moves_it_to_front_and_limits_to_ten():
    state = {}
    active = sessions.ensure_agent_chats(state)
    for index in range(12):
        chat_id = f"chat-{index}"
        sessions.save_chat_messages(
            state,
            chat_id,
            [_msg("user", f"Вопрос {index}"), _msg("assistant", f"Ответ {index}")],
        )
    assert sessions.get_active_chat_id(state) == active
    chats = sessions.get_chats(state)
    assert len(chats) == sessions.MAX_AGENT_CHATS
    assert [chat["id"] for chat in chats] == [
        f"chat-{i}" for i in range(11, 1, -1)
    ]
    # Обновление старого чата поднимает его наверх.
    sessions.save_chat_messages(
        state,
        "chat-5",
        [_msg("user", "Вопрос 5"), _msg("assistant", "Обновлённый ответ")],
    )
    assert sessions.get_chats(state)[0]["id"] == "chat-5"


def test_new_chat_starts_empty_and_first_message_adds_it_to_history():
    state = {
        sessions.AGENT_CHATS_KEY: [
            sessions.make_chat(
                [_msg("user", "Старый вопрос"), _msg("assistant", "Старый ответ")],
                chat_id="old",
            )
        ],
        sessions.AGENT_ACTIVE_CHAT_KEY: "old",
    }

    new_id = sessions.create_new_chat(state)

    assert new_id != "old"
    assert sessions.get_active_chat_id(state) == new_id
    assert sessions.get_active_messages(state) == []
    assert [chat["id"] for chat in sessions.get_chats(state)] == ["old"]

    sessions.save_chat_messages(
        state,
        new_id,
        [_msg("user", "Новый вопрос"), _msg("assistant", "Новый ответ")],
    )
    assert [chat["id"] for chat in sessions.get_chats(state)] == [new_id, "old"]
    assert sessions.get_chats(state)[0]["title"] == "Новый вопрос"


def test_switch_chat_restores_messages_and_ignores_unknown_id():
    state = {
        sessions.AGENT_CHATS_KEY: [
            sessions.make_chat([_msg("user", "Первый"), _msg("assistant", "1")], chat_id="a"),
            sessions.make_chat([_msg("user", "Второй"), _msg("assistant", "2")], chat_id="b"),
        ],
        sessions.AGENT_ACTIVE_CHAT_KEY: "a",
    }

    assert sessions.switch_chat(state, "b") is True
    assert sessions.get_active_chat_id(state) == "b"
    assert sessions.get_active_messages(state)[0]["content"] == "Второй"
    assert sessions.switch_chat(state, "missing") is False
    assert sessions.get_active_chat_id(state) == "b"


def test_state_normalization_drops_empty_and_duplicate_chats():
    state = {
        sessions.AGENT_CHATS_KEY: [
            {"id": "a", "messages": []},
            {"id": "b", "messages": [_msg("user", "Первый"), _msg("assistant", "1")]},
            {"id": "b", "messages": [_msg("user", "Дубликат"), _msg("assistant", "2")]},
            {"id": "c", "messages": [_msg("user", "Третий"), _msg("assistant", "3")]},
        ],
        sessions.AGENT_ACTIVE_CHAT_KEY: "b",
    }

    sessions.ensure_agent_chats(state)

    assert [chat["id"] for chat in sessions.get_chats(state)] == ["b", "c"]
