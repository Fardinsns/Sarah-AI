import atexit
import json
import os
import queue
import sys
import threading
from datetime import datetime
from pathlib import Path

import yaml
from dotenv import load_dotenv
from google import genai
from google.genai import types

from recognition import VoiceBridge

MODEL_NAME = "gemini-3.5-flash-lite"
TEMPERATURE = 0.7
MAX_HISTORY_MESSAGES_TO_LOAD = 5
PLACEHOLDER_API_KEY = "your_api_key_here"
DEFAULT_TOOL_FLAGS = {"web_search": False}

BASE_DIR = Path(__file__).resolve().parent
CHARACTER_FILE = BASE_DIR / "character.yaml"
MEMORY_FILE = BASE_DIR / "memory.json"
HISTORY_FILE = BASE_DIR / "history.json"
TOOLS_FILE = BASE_DIR / "tools.json"
LOG_FILE = BASE_DIR / "chat_history.log"
ENV_FILE = BASE_DIR / ".env"


def _make_default_thinking_config():
    for kwargs in ({"thinking_level": "minimal"}, {"thinking_budget": 0}):
        try:
            return types.ThinkingConfig(**kwargs)
        except Exception:
            continue
    return None


_THINKING_CONFIG = _make_default_thinking_config()
_THINKING_DISABLED = False


def _is_thinking_error(e: BaseException) -> bool:
    s = str(e).lower()
    return any(k in s for k in (
        "thinking", "thinking_config", "thinking_level", "thinking_budget",
        "unknown field", "unsupported",
    ))


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_json_file(path: Path, default):
    try:
        text = path.read_text(encoding="utf-8").strip()
        return json.loads(text) if text else default
    except FileNotFoundError:
        return default
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as e:
        print(f"[Warning] Could not read {path.name} ({e}). Using default.")
        return default


def save_json_file(path: Path, data) -> None:
    try:
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    except OSError as e:
        print(f"[Warning] Could not save {path.name}: {e}")


def _save_history_sync(history: list) -> None:
    save_json_file(HISTORY_FILE, history)


def _log_chat_sync(role_tag: str, text: str) -> None:
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"[{now_iso()}] {role_tag}: {text}\n")
    except OSError as e:
        print(f"[Warning] Could not write to {LOG_FILE.name}: {e}")


_write_queue = queue.Queue()


def _writer_loop() -> None:
    while True:
        fn, args = _write_queue.get()
        try:
            fn(*args)
        except Exception as e:
            print(f"[Warning] Background write failed: {e}")
        finally:
            _write_queue.task_done()


threading.Thread(target=_writer_loop, daemon=True, name="writer").start()
atexit.register(_write_queue.join)


def save_history(history: list) -> None:
    _write_queue.put((_save_history_sync, (list(history),)))


def log_chat(role_tag: str, text: str) -> None:
    _write_queue.put((_log_chat_sync, (role_tag, text)))


def short_error_reason(error: Exception) -> str:
    first = (str(error).strip().splitlines() or [""])[0]
    reason = f"{type(error).__name__}: {first}" if first else type(error).__name__
    return reason[:200]


def is_real_api_key(key) -> bool:
    return bool(key) and key.strip() != PLACEHOLDER_API_KEY


def load_character_text() -> str:
    fallback = "You are Sarah, a friendly, concise, and helpful assistant."
    try:
        data = yaml.safe_load(CHARACTER_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        print(f"[Warning] {CHARACTER_FILE.name} not found. Using default persona.")
        return fallback
    except (yaml.YAMLError, OSError, UnicodeDecodeError) as e:
        print(f"[Warning] Could not read {CHARACTER_FILE.name} "
              f"({short_error_reason(e)}). Using default persona.")
        return fallback
    if isinstance(data, dict):
        for key in ("persona", "system_prompt", "character", "prompt"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    elif isinstance(data, str) and data.strip():
        return data.strip()
    print(f"[Warning] {CHARACTER_FILE.name} has no persona text. Using default.")
    return fallback


def load_memory() -> list:
    data = load_json_file(MEMORY_FILE, [])
    if not isinstance(data, list):
        print(f"[Warning] {MEMORY_FILE.name} should be a list. Using [].")
        return []
    return [str(x).strip() for x in data if str(x).strip()]


def load_tool_flags() -> dict:
    data = load_json_file(TOOLS_FILE, dict(DEFAULT_TOOL_FLAGS))
    return data if isinstance(data, dict) else dict(DEFAULT_TOOL_FLAGS)


def load_config() -> dict:
    load_dotenv(ENV_FILE, override=True)
    return {
        "api_key": (os.getenv("GEMINI_API_KEY") or "").strip(),
        "persona": load_character_text(),
        "memory": load_memory(),
        "tool_flags": load_tool_flags(),
    }


def build_system_instruction(persona: str, memory: list) -> str:
    if not memory:
        return persona
    facts = "\n".join(f"- {f}" for f in memory)
    return f"{persona}\n\nKnown facts about the user:\n{facts}"


def build_tools(tool_flags: dict) -> list:
    tools = []
    if tool_flags.get("web_search") is True:
        try:
            from tools.web_search import get_web_search_tool
            tools.append(get_web_search_tool())
        except Exception as e:
            print(f"[Warning] Could not enable web_search "
                  f"({short_error_reason(e)}). Continuing without it.")
    return tools


def warm_up(client) -> None:
    global _THINKING_DISABLED
    kwargs = dict(max_output_tokens=1, temperature=0.0)
    if _THINKING_CONFIG is not None and not _THINKING_DISABLED:
        kwargs["thinking_config"] = _THINKING_CONFIG
    try:
        client.models.generate_content(
            model=MODEL_NAME, contents="ping",
            config=types.GenerateContentConfig(**kwargs),
        )
        return
    except Exception as e:
        if not _THINKING_DISABLED and _is_thinking_error(e):
            _THINKING_DISABLED = True
    try:
        client.models.generate_content(
            model=MODEL_NAME, contents="ping",
            config=types.GenerateContentConfig(max_output_tokens=1),
        )
    except Exception:
        pass


def history_to_contents(history: list) -> list:
    valid = [
        t for t in history
        if isinstance(t, dict)
        and t.get("role") in ("user", "model")
        and isinstance(t.get("text"), str)
        and t["text"].strip()
    ][-MAX_HISTORY_MESSAGES_TO_LOAD:]
    while valid and valid[0]["role"] != "user":
        valid = valid[1:]
    return [types.Content(role=t["role"], parts=[types.Part(text=t["text"])])
            for t in valid]


def create_chat(session: dict):
    kwargs = dict(
        system_instruction=session["system_instruction"],
        temperature=TEMPERATURE,
        tools=session["tools"] or None,
    )
    if _THINKING_CONFIG is not None and not _THINKING_DISABLED:
        kwargs["thinking_config"] = _THINKING_CONFIG
    return session["client"].chats.create(
        model=MODEL_NAME,
        config=types.GenerateContentConfig(**kwargs),
        history=history_to_contents(session["history"]),
    )


def apply_config(session: dict, config: dict) -> None:
    session["memory"] = config["memory"]
    session["system_instruction"] = build_system_instruction(
        config["persona"], config["memory"])
    session["tools"] = build_tools(config["tool_flags"])
    session["chat"] = create_chat(session)


def emit(text: str) -> None:
    if text:
        sys.stdout.write(text)
        sys.stdout.flush()


def stream_reply(chat, user_text: str) -> str:
    parts, prefix_printed = [], False
    try:
        for chunk in chat.send_message_stream(user_text):
            piece = chunk.text or ""
            if not piece:
                continue
            if not prefix_printed:
                print("Sarah-AI: ", end="", flush=True)
                prefix_printed = True
            parts.append(piece)
            emit(piece)
    except Exception:
        if prefix_printed:
            print()
        raise
    full_reply = "".join(parts)
    if not full_reply.strip():
        print("Sarah-AI: (No reply was returned. Try rephrasing.)")
        return ""
    print()
    return full_reply


def send_with_fallback(session: dict, user_text: str) -> str:
    global _THINKING_DISABLED
    try:
        return stream_reply(session["chat"], user_text)
    except Exception as e:
        if not _THINKING_DISABLED and _is_thinking_error(e):
            _THINKING_DISABLED = True
            print("[Note] Model rejected thinking config; retrying without it.")
            session["chat"] = create_chat(session)
            return stream_reply(session["chat"], user_text)
        raise


def extract_and_save_memory(user_text: str) -> None:
    return None


def handle_slash_command(user_input: str, session: dict):
    raw = user_input.strip().lower()
    if not raw:
        return None
    cmd = raw[1:] if raw.startswith("/") else raw

    if cmd in ("exit", "quit"):
        print("Sarah-AI: Goodbye! See you next time.")
        return "exit"

    if cmd == "clear":
        session["history"] = []
        save_history(session["history"])
        session["chat"] = create_chat(session)
        print("[Conversation cleared. Memory facts kept.]")
        return "handled"

    if cmd == "lang":
        session["voice"].toggle_language()
        return "handled"

    if cmd == "reload":
        config = load_config()
        if is_real_api_key(config["api_key"]):
            if config["api_key"] != session["api_key"]:
                session["client"] = genai.Client(api_key=config["api_key"])
                session["api_key"] = config["api_key"]
                threading.Thread(target=warm_up, args=(session["client"],),
                                 daemon=True).start()
        else:
            print("[Warning] No valid GEMINI_API_KEY - keeping previous key.")
        try:
            apply_config(session, config)
        except Exception as e:
            print(f"[Warning] Reload failed ({short_error_reason(e)}). "
                  "Previous settings still active.")
            return "handled"
        active = [n for n, on in config["tool_flags"].items() if on is True]
        print(f"[Reloaded. Active tools: {', '.join(active) if active else 'none'}]")
        return "handled"

    if cmd == "memory":
        memory = load_memory()
        print("[Memory is empty.]" if not memory
              else "[Memory]\n" + json.dumps(memory, indent=2, ensure_ascii=False))
        return "handled"

    return None


def keyboard_loop(input_queue: queue.Queue) -> None:
    while True:
        try:
            line = input()
        except EOFError:
            input_queue.put(("text", "exit"))
            return
        input_queue.put(("text", line))


def handle_input(session: dict, source: str, raw: str) -> bool:
    user_text = raw.strip()
    if not user_text:
        return False

    if source == "voice":
        session["voice"].announce(user_text)
    else:
        try:
            result = handle_slash_command(user_text, session)
        except Exception as e:
            print(f"[Warning] Command failed: {short_error_reason(e)}")
            return False
        if result == "exit":
            return True
        if result == "handled":
            return False

    log_chat("USER", user_text)
    user_ts = now_iso()
    extract_and_save_memory(user_text)

    try:
        reply = send_with_fallback(session, user_text)
    except KeyboardInterrupt:
        print("\n[Reply cancelled.]")
        session["chat"] = create_chat(session)
        return False
    except Exception as e:
        reason = short_error_reason(e)
        print(f"Sarah-AI: Sorry, I hit an error: {reason}")
        log_chat("ERROR", reason)
        session["chat"] = create_chat(session)
        return False

    if not reply:
        log_chat("ERROR", "The model returned an empty reply.")
        session["chat"] = create_chat(session)
        return False

    log_chat("SARAH-AI", reply)
    session["history"].append({"role": "user", "text": user_text, "timestamp": user_ts})
    session["history"].append({"role": "model", "text": reply, "timestamp": now_iso()})
    save_history(session["history"])
    return False


def shutdown(voice: VoiceBridge) -> None:
    voice.close()
    _write_queue.join()
    sys.stdout.flush()
    os._exit(0)


def main() -> None:
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    if str(BASE_DIR) not in sys.path:
        sys.path.insert(0, str(BASE_DIR))

    config = load_config()
    if not is_real_api_key(config["api_key"]):
        print("Sarah-AI could not start: GEMINI_API_KEY is missing.")
        print(f"  1. Open: {ENV_FILE}")
        print("  2. Add:  GEMINI_API_KEY=your_real_key")
        print("  3. Re-run.  (Key: https://aistudio.google.com/apikey)")
        sys.exit(1)

    history = load_json_file(HISTORY_FILE, [])
    if not isinstance(history, list):
        print(f"[Warning] {HISTORY_FILE.name} should be a list. Starting empty.")
        history = []

    client = genai.Client(api_key=config["api_key"])
    input_queue = queue.Queue()
    voice = VoiceBridge(input_queue)

    session = {
        "api_key": config["api_key"],
        "client": client,
        "history": history,
        "voice": voice,
    }
    try:
        apply_config(session, config)
    except Exception as e:
        print(f"Sarah-AI could not start: {short_error_reason(e)}")
        sys.exit(1)

    threading.Thread(target=warm_up, args=(client,), daemon=True).start()

    try:
        voice.start()
    except OSError as e:
        print(f"[Warning] Voice input disabled ({short_error_reason(e)}).")

    threading.Thread(target=keyboard_loop, args=(input_queue,),
                     daemon=True, name="keyboard").start()

    print("Sarah-AI is ready. Type or speak. Commands: /clear  /reload  /memory  /lang  exit")
    voice.ready()

    while True:
        try:
            source, raw = input_queue.get(timeout=0.2)
        except queue.Empty:
            continue
        except KeyboardInterrupt:
            print("\nSarah-AI: Goodbye! See you next time.")
            break

        voice.busy()
        if handle_input(session, source, raw):
            break
        voice.ready()

    shutdown(voice)


if __name__ == "__main__":
    main()