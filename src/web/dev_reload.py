"""
Development-only live reload.

Keeps the browser in sync with the source tree so editing a template, stylesheet
or script never means restarting the server:

* Jinja re-reads templates on every request (``TEMPLATES_AUTO_RELOAD``).
* HTML and static responses are sent ``no-store`` so the browser can't show a
  stale copy after an edit.
* A small script is injected into every HTML page. It listens on an SSE stream
  that publishes a token derived from the newest mtime under templates/static
  plus this process's start time. When the token changes the page reloads.

Because the token includes the process start time, a Flask reloader restart
(triggered by a ``.py`` edit) also refreshes the browser: the stream drops, the
client reconnects automatically, and the new token differs.

Disable with ``DEV_LIVERELOAD=0``.
"""
import os
import time
from pathlib import Path

from flask import Blueprint, Response, current_app

WATCHED_SUFFIXES = ('.html', '.css', '.js', '.svg')
SKIP_DIRS = {'__pycache__', '.git', 'node_modules', '.venv', 'uploads'}
POLL_SECONDS = 0.75
HEARTBEAT_SECONDS = 15

dev_bp = Blueprint('dev_reload', __name__)

_PROCESS_START = str(int(time.time()))


def _watch_roots() -> list:
    web_dir = Path(__file__).resolve().parent
    return [web_dir / 'templates', web_dir / 'static']


def _fingerprint() -> str:
    """Newest mtime/size across every watched asset, as a comparable token."""
    latest = 0.0
    count = 0
    for root in _watch_roots():
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for filename in filenames:
                if not filename.endswith(WATCHED_SUFFIXES):
                    continue
                try:
                    stat = os.stat(os.path.join(dirpath, filename))
                except OSError:
                    continue
                latest = max(latest, stat.st_mtime)
                count += 1
    return f"{_PROCESS_START}-{latest:.3f}-{count}"


@dev_bp.route('/__dev/reload')
def reload_stream():
    def stream():
        token = _fingerprint()
        yield f"data: {token}\n\n"
        idle = 0.0
        while True:
            time.sleep(POLL_SECONDS)
            current = _fingerprint()
            if current != token:
                token = current
                idle = 0.0
                yield f"data: {token}\n\n"
                continue
            idle += POLL_SECONDS
            if idle >= HEARTBEAT_SECONDS:
                idle = 0.0
                yield ": keep-alive\n\n"

    return Response(stream(), mimetype='text/event-stream', headers={
        'Cache-Control': 'no-cache, no-store',
        'X-Accel-Buffering': 'no',
        'Connection': 'keep-alive',
    })


_CLIENT_SNIPPET = """
<script data-dev-livereload>
(function () {
    if (window.__devLiveReload) return;
    window.__devLiveReload = true;
    var token = null;
    var source = new EventSource('/__dev/reload');
    source.onmessage = function (event) {
        if (token === null) { token = event.data; return; }
        if (event.data !== token) { source.close(); location.reload(); }
    };
})();
</script>
""".strip()


def init_dev_reload(app):
    """Attach live reload to a development app. No-op unless debugging."""
    if not app.config.get('DEBUG') or os.environ.get('DEV_LIVERELOAD') == '0':
        return

    app.config['TEMPLATES_AUTO_RELOAD'] = True
    app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0
    app.jinja_env.auto_reload = True
    app.register_blueprint(dev_bp)

    @app.after_request
    def _inject_live_reload(response):
        if response.direct_passthrough:
            return response

        # Never let the browser cache dev assets - a stale page defeats the point.
        if response.mimetype in ('text/html', 'text/css', 'application/javascript',
                                 'text/javascript'):
            response.headers['Cache-Control'] = 'no-store, must-revalidate'

        if response.mimetype != 'text/html' or response.status_code != 200:
            return response

        try:
            body = response.get_data(as_text=True)
        except (UnicodeDecodeError, RuntimeError):
            return response

        if 'data-dev-livereload' in body:
            return response

        marker = '</body>'
        index = body.rfind(marker)
        if index == -1:
            return response

        response.set_data(body[:index] + _CLIENT_SNIPPET + '\n' + body[index:])
        return response

    app.logger.info("Live reload enabled - edit templates/static and the page refreshes itself.")
