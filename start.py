import os
import subprocess
import sys
import time


def main() -> None:
    backend_port = os.getenv("BACKEND_PORT", "8000")
    frontend_port = os.getenv("FRONTEND_PORT", "8501")

    python_exe = sys.executable  # ensures we use the current (venv) interpreter

    # Start FastAPI backend with uvicorn
    print(f"Starting FastAPI backend on port {backend_port}...")
    subprocess.Popen(
        [
            python_exe,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "0.0.0.0",
            "--port",
            backend_port,
        ]
    )

    # Give backend a moment to start
    time.sleep(5)

    # Start Streamlit frontend (this will block while running)
    print(f"Starting Streamlit frontend on port {frontend_port}...")
    subprocess.call(
        [
            python_exe,
            "-m",
            "streamlit",
            "run",
            "frontend/app.py",
            "--server.port",
            frontend_port,
            "--server.address",
            "0.0.0.0",
        ]
    )


if __name__ == "__main__":
    main()


