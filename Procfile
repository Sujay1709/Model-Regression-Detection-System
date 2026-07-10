# Heroku-style process file. Used by Heroku, Render (if not using
# a Dockerfile), Railway, and most other PaaS providers. Declares
# the web process type and the command to run.
#
# Note: the Dockerfile's ENTRYPOINT/CMD takes precedence when
# running in a containerized deploy. The Procfile is for
# non-containerized PaaS targets (Heroku classic, etc.).
web: gunicorn --bind 0.0.0.0:$PORT --workers 1 --timeout 60 webui.app:create_app\(\)
