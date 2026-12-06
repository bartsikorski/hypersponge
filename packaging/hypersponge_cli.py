"""PyInstaller entry: console hypersponge-cli.exe (gui / render / bench / info)."""
import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from hypersponge.cli import main
    sys.exit(main())
