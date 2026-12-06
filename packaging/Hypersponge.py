"""PyInstaller entry: windowed Hypersponge.exe."""
import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from hypersponge.launcher import main
    sys.exit(main())
