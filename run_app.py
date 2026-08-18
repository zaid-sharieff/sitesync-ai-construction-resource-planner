"""
Application launcher script.
Simplifies starting the Streamlit application.
"""
import subprocess
import sys
import os
from pathlib import Path


def main():
    """Launch the Streamlit application."""
    # Get the path to frontend app
    project_root = Path(__file__).parent.absolute()
    frontend_app = project_root / 'frontend' / 'app.py'

    if not frontend_app.exists():
        print(f"❌ Error: Frontend app not found at {frontend_app}")
        sys.exit(1)

    print("🚀 Launching Construction Resource Planner...")
    print(f"📍 Frontend: {frontend_app}")
    print("\n" + "="*50)
    print("The application will open in your browser.")
    print("Press Ctrl+C to stop the server.")
    print("="*50 + "\n")

    try:
        # Launch Streamlit
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", str(frontend_app)],
            check=False
        )
    except KeyboardInterrupt:
        print("\n\n👋 Application stopped.")
    except Exception as e:
        print(f"❌ Error launching application: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
