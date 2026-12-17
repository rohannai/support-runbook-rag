# Support Runbook RAG

Ask questions about local support runbooks and get answers with file and line citations. The demo uses fictional policies for access, incidents, releases, and data restoration. It supports Markdown and plain text.

## Try retrieval without a model

Requires Python 3.10 or newer. Run from the project root. The core uses the Python standard library.

```sh
python runbook_rag.py index runbooks
python runbook_rag.py search "How long does contractor VPN access last?"
python runbook_rag.py evaluate
python -m unittest discover -s tests -v
```

The first result links the 30-day policy to the exact evidence at `access.md:4-4`. Point the index command at your own folder to search other Markdown and text files.

## Generate an answer with Ollama

Start the Ollama desktop app or run `ollama serve` in another terminal. Install the chat model if needed.

```sh
ollama pull llama3
python runbook_rag.py ask "How long does contractor VPN access last?"
```

The command sends retrieved passages to Ollama, requests structured claims and source IDs, and maps accepted IDs back to source file and line ranges. An empty retrieval or an empty claims list produces an abstention. Invalid citations produce an error. Set `OLLAMA_URL` or supply `--ollama-url` before the subcommand to select a server.

### Hybrid retrieval

Build a separate index with Ollama embeddings. The search ranks passages with BM25 and cosine similarity, then combines both rankings with reciprocal rank fusion. Use the same index path in subsequent commands.

```sh
ollama pull nomic-embed-text
python runbook_rag.py --index .rag-index.json index runbooks --embed-model nomic-embed-text
python runbook_rag.py search "What sign-off do I need to recover production data?"
python runbook_rag.py ask "What sign-off do I need to recover production data?"
python runbook_rag.py evaluate
```

The hybrid build replaces the index at the supplied path. Rebuild the index whenever documents or the embedding model change. Use `--min-cosine` to change the semantic cutoff. The CLI defaults to a local Ollama instance and stores indexed document text on disk.

## Design and evaluation

1. **Index** paragraph-sized passages with the nearest section heading, relative file path, and line ranges.
2. **Retrieve** with BM25 alone or with BM25 plus normalized embeddings.
3. **Answer** using only retrieved passages. Validate that each returned claim references retrieved source IDs.

The bundled [evaluation set](eval/cases.json) has 14 questions, including four with no supported answer. With BM25, the expected evidence was ranked first on all 10 answerable questions. Two unsupported questions returned no candidates. The other two retrieved related passages, which is why the answer stage also has an abstention path.

These measurements cover evidence retrieval on fictional fixtures. Unit tests exercise citation checks, abstention, index persistence, and hybrid ranking with controlled model responses. Citation validation checks that a source was retrieved. It does not verify that the source entails the claim. Exact vector search and paragraph chunking are intended for small collections.

## Project map

| Path | Purpose |
| --- | --- |
| [runbook_rag.py](runbook_rag.py) | Index, retrieval, Ollama integration, and CLI |
| [runbooks/](runbooks/) | Fictional Markdown corpus |
| [eval/cases.json](eval/cases.json) | Expected evidence and unsupported questions |
| [tests/](tests/) | Deterministic tests for ranking and citation behavior |
