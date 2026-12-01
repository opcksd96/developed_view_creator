"""HISTORICA - The Map Unfolder スタンドアロン起動ランチャー。

webapp/server.py の FastAPI アプリをローカルホストで起動し、
準備ができたら既定のブラウザで UI を開く。
PyInstaller で固めた場合も、ソースのまま `python app_main.py` でも動く。
"""
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser


def _base_dir():
    # PyInstaller (frozen) では _MEIPASS、通常実行ではこのファイルの場所
    return getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))


BASE_DIR = _base_dir()
os.chdir(BASE_DIR)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


def _pick_port(start=8000, tries=20):
    for port in range(start, start + tries):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("空きポートが見つかりませんでした")


def _open_browser_when_ready(port):
    url = f"http://127.0.0.1:{port}/"
    deadline = time.time() + 120
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.5)
    webbrowser.open(url)


def main():
    from webapp.server import app
    import uvicorn

    port = _pick_port()
    print("=" * 60)
    print(" HISTORICA - The Map Unfolder")
    print(f" 起動中... ブラウザで http://127.0.0.1:{port}/ を開きます")
    print(" 終了するには、このウィンドウを閉じるか Ctrl+C を押してください")
    print("=" * 60, flush=True)
    threading.Thread(target=_open_browser_when_ready, args=(port,), daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
