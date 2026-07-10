"""Entry point for `python -m webui`.

Makes the package behave like a runnable module. Without this,
`python -m webui.app` works (because webui/app.py has top-level
side effects via _register_routes being called from the module
import) but `python -m webui` does not.

The dev server here is Flask's built-in. For production, use
`make webui-prod` which runs gunicorn against the same `app`
object. The `create_app()` factory is what both paths call so the
configuration is identical between dev and prod.
"""

from __future__ import annotations

import os

from webui.app import create_app


def main() -> None:
    app = create_app()
    # Port comes from $PORT if set, else 5000. Render sets PORT=10000
    # but we default to 5000 for local dev so the URL is predictable.
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "127.0.0.1")
    # debug=False is important: the dev server is single-threaded and
    # the reloader spawns a child process that double-prints logs and
    # is harder to debug. Use Flask's own server only for local
    # testing; gunicorn is the production path.
    app.run(host=host, port=port, debug=False)


if __name__ == "__main__":
    main()
