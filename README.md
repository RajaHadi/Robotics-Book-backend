# Backend - RAG Pipeline

This directory contains the Python backend for the Physical AI & Humanoid Robotics book project.

## Components

- **Retrieval Validation**: A tool to verify the Qdrant retrieval pipeline.

## Setup

1.  **Install Dependencies**:
    Using `uv`:
    ```bash
    uv sync
    ```
    Or pip:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Environment Variables**:
    Create `.env` file with:
    ```ini
    COHERE_API_KEY=your_key
    QDRANT_URL=your_url
    QDRANT_API_KEY=your_key
    QDRANT_COLLECTION=rag_embedding
    ```

## Tools

### Retrieval Validator (`src/retrieve.py`)

Validates that the Qdrant vector database is reachable and returning relevant results for queries using Cohere embeddings.

**Usage:**

1.  **Basic Query**:
    ```bash
    python src/retrieve.py query "What is ROS2?"
    ```

2.  **Advanced Query (with limit and threshold)**:
    ```bash
    python src/retrieve.py query "Digital Twin" --limit 3 --threshold 0.7
    ```

3.  **JSON Output (for automated verification)**:
    ```bash
    python src/retrieve.py query "ROS2" --json
    ```

**Options:**
- `query [QUERY_TEXT]`: The natural language query.
- `--limit`, `-n`: Number of results to return (default: 5).
- `--threshold`, `-t`: Minimum similarity score filter (default: 0.0).
- `--json`: Output results as JSON string.