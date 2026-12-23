gunicorn -w 1 -k gthread --threads 4 --timeout 120 --graceful-timeout 30 -b 0.0.0.0:$PORT app:app
