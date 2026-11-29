import json
import os
import queue
import shutil
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

HOST = "localhost"
PORT = 8000
URL = f"http://{HOST}:{PORT}"
LANGUAGES = ("en-US", "bn-BD")
LANGUAGE_NAMES = {"en-US": "English", "bn-BD": "Bangla"}
PROMPT = "You: "
LISTENING = "[Listening] "
CLEAR_LINE = "\r\033[K"
POLL_TIMEOUT = 25

PAGE = """<!doctype html>
<meta charset="utf-8">
<title>Sarah-AI Voice</title>
<style>
body{margin:0;height:100vh;display:grid;place-items:center;background:#111;color:#eee;font:16px system-ui}
main{text-align:center;max-width:40em;padding:1em}
button{font:inherit;padding:.6em 1.2em;border:0;border-radius:8px;cursor:pointer}
#t{min-height:3em;opacity:.7}
</style>
<main>
<h2>Sarah-AI Voice</h2>
<p id="s">Starting...</p>
<button id="b" type="button"></button>
<p id="t"></p>
<small>Press Delete to switch language</small>
</main>
<script>
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
const names = {"en-US": "English", "bn-BD": "Bangla"};
const fatalErrors = ["not-allowed", "service-not-allowed", "audio-capture", "language-not-supported"];
const $ = id => document.getElementById(id);
let rec = null, lang = "en-US", version = -1, fatal = false, chain = Promise.resolve();

const send = body => {
  chain = chain.then(() => fetch("/event", {method: "POST", body: JSON.stringify(body)})).catch(() => {});
};

const start = () => {
  try { rec.start(); } catch (e) {}
};

const apply = s => {
  if (s.v <= version) return;
  version = s.v;
  lang = s.lang;
  $("b").textContent = names[lang] + " (" + lang + ")";
  if (!rec) return;
  const recover = fatal;
  fatal = false;
  rec.lang = lang;
  if (recover) start(); else rec.abort();
};

const toggle = () => fetch("/toggle", {method: "POST"}).then(r => r.json()).then(apply).catch(() => {});

const poll = async () => {
  for (;;) {
    try {
      apply(await (await fetch("/lang?v=" + version)).json());
    } catch (e) {
      await new Promise(r => setTimeout(r, 1000));
    }
  }
};

if (SR) {
  rec = new SR();
  rec.continuous = true;
  rec.interimResults = true;
  rec.lang = lang;
  rec.onstart = () => { $("s").textContent = "Listening: " + names[lang]; };
  rec.onresult = e => {
    const finals = [];
    let interim = "";
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const r = e.results[i];
      if (r.isFinal) finals.push(r[0].transcript); else interim += r[0].transcript;
    }
    $("t").textContent = interim || finals.join(" ");
    send({finals, interim});
  };
  rec.onerror = e => {
    if (!fatalErrors.includes(e.error)) return;
    fatal = true;
    $("s").textContent = "Stopped: " + e.error;
    send({error: e.error});
  };
  rec.onend = () => { if (!fatal) setTimeout(start, 200); };
  start();
} else {
  $("s").textContent = "Speech recognition is not supported in this browser. Use Chrome or Edge.";
}

$("b").onclick = toggle;
addEventListener("keydown", e => {
  if (e.code === "Delete") {
    e.preventDefault();
    toggle();
  }
});
poll();
</script>
""".encode("utf-8")


class QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        return None


class VoiceBridge:
    def __init__(self, input_queue: queue.Queue):
        self.input_queue = input_queue
        self._cond = threading.Condition()
        self._language = LANGUAGES[0]
        self._version = 0
        self._busy = False
        self._closed = False
        self._interim_shown = False
        self._server = None
        if os.name == "nt":
            os.system("")

    @staticmethod
    def _write(text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()

    def _state(self) -> dict:
        return {"lang": self._language, "v": self._version}

    def _notice(self, text: str, redraw: bool) -> None:
        if redraw and self._busy:
            return
        self._write(f"{CLEAR_LINE}{text}\n{PROMPT if redraw else ''}")
        self._interim_shown = False

    def _show_interim(self, text: str) -> None:
        room = max(shutil.get_terminal_size().columns - len(LISTENING) - 1, 1)
        self._write(f"{CLEAR_LINE}{LISTENING}{text[-room:]}")
        self._interim_shown = True

    def start(self) -> None:
        self._server = QuietServer((HOST, PORT), self._make_handler())
        threading.Thread(target=self._server.serve_forever, daemon=True, name="voice-server").start()
        webbrowser.open(URL)

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()

    def busy(self) -> None:
        with self._cond:
            self._busy = True
            if self._interim_shown:
                self._write(CLEAR_LINE)
                self._interim_shown = False

    def ready(self) -> None:
        with self._cond:
            self._busy = False
            self._write(PROMPT)

    def announce(self, text: str) -> None:
        with self._cond:
            self._write(f"{CLEAR_LINE}You (voice): {text}\n")

    def toggle_language(self, redraw: bool = False) -> dict:
        with self._cond:
            self._language = LANGUAGES[1 - LANGUAGES.index(self._language)]
            self._version += 1
            self._cond.notify_all()
            name = LANGUAGE_NAMES[self._language]
            self._notice(f"[Language: {name} ({self._language})]", redraw)
            return self._state()

    def wait_state(self, known: int) -> dict:
        with self._cond:
            self._cond.wait_for(lambda: self._closed or self._version > known, POLL_TIMEOUT)
            return self._state()

    def handle_event(self, data: dict) -> None:
        raw = data.get("finals")
        finals = [t.strip() for t in raw if isinstance(t, str) and t.strip()] if isinstance(raw, list) else []
        interim = data.get("interim")
        error = data.get("error")
        with self._cond:
            for text in finals:
                self.input_queue.put(("voice", text))
            if isinstance(error, str):
                self._notice(f"[Voice stopped: {error}]", True)
            elif isinstance(interim, str) and interim.strip() and not self._busy:
                self._show_interim(interim.strip())
            elif self._interim_shown:
                self._write(CLEAR_LINE + PROMPT)
                self._interim_shown = False

    def _make_handler(self):
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                return None

            def _reply(self, status, body, content_type):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _json(self, payload):
                self._reply(200, json.dumps(payload).encode("utf-8"), "application/json")

            def do_GET(self):
                url = urlsplit(self.path)
                if url.path == "/":
                    self._reply(200, PAGE, "text/html; charset=utf-8")
                elif url.path == "/lang":
                    try:
                        known = int(parse_qs(url.query)["v"][0])
                    except (KeyError, IndexError, ValueError):
                        known = -1
                    self._json(bridge.wait_state(known))
                else:
                    self._reply(404, b"", "text/plain")

            def do_POST(self):
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    data = json.loads(self.rfile.read(length) or b"{}")
                    if not isinstance(data, dict):
                        raise ValueError
                except ValueError:
                    self._reply(400, b"{}", "application/json")
                    return
                if self.path == "/toggle":
                    self._json(bridge.toggle_language(redraw=True))
                elif self.path == "/event":
                    bridge.handle_event(data)
                    self._json({})
                else:
                    self._reply(404, b"", "text/plain")

        return Handler
