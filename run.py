import truststore

truststore.inject_into_ssl()

from app.main import create_app

app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=True, use_reloader=True)
