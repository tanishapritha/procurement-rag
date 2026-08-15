# Procurement Intelligence AI

A Python project for building procurement document intelligence capabilities.

**Current stage:** Day 2 — ingestion (foundation setup complete; pipeline not yet implemented)

## Setup

```powershell
# Create virtual environment (Windows)
python -m venv .venv

# Activate virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

## Activate virtual environment

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**

```cmd
.venv\Scripts\activate.bat
```

## Run tests

```powershell
pytest
```

## Project structure

```text
procurement-rag/
├── app/
│   ├── __init__.py
│   ├── ingestion/          # Document ingestion (next step)
│   ├── models/             # Data models
│   ├── config/             # Environment configuration
│   └── logging_config.py   # Standard logging setup
├── data/
│   ├── raw/                # Source procurement documents
│   └── processed/          # Generated output (gitignored)
├── scripts/
├── tests/
├── .env                    # Local environment (not committed)
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

Copy `.env.example` to `.env` and adjust values as needed for local development.
