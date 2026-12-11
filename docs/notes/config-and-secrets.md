# Configuration and secrets: implementation steps

Goal: one settings class reads every setting from environment variables, a placeholder
`.env.example` is committed, and the real `.env`, contracts, model caches and generated
PDFs never reach Git.

## Where things go

| What | Where |
|---|---|
| Settings class | `src/lexguard/config.py`. Put it at the package root, not inside `api/`, because ingestion, retrieval, the agents and the workers all need it. |
| Placeholder env file | `.env.example` at the repo root (committed) |
| Real env file | `.env` at the repo root (never committed) |
| Ignore rules | `.gitignore` at the repo root |
| Test | `tests/test_config.py` |

## Steps

### 1. Add the dependency
- [ ] Add `pydantic-settings` as a normal dependency, not a dev one: `uv add pydantic-settings`.

### 2. Build the settings class in `src/lexguard/config.py`
- [ ] Create one class that inherits from pydantic-settings' `BaseSettings`.
- [ ] Have it read from environment variables, falling back to a `.env` file. Real
      environment variables should win over the file (this is the default).
- [ ] Give every variable a shared prefix such as `LEXGUARD_`, so the names don't clash with
      other tools on your machine.
- [ ] Add one field for each of these:
  - database URL
  - Redis URL
  - MinIO endpoint, access key, secret key and bucket name
  - LLM provider keys (one per provider you plan to use)
  - EDGAR contact name and EDGAR contact email
- [ ] Give every key, password and secret the `SecretStr` type. That way, printing or logging
      the settings shows `**********`. Read the real value only at the point where you use it.
- [ ] Use pydantic's URL and email types for the URLs and the EDGAR email, so a malformed
      value fails at startup instead of halfway through a job.
- [ ] Give harmless local values (localhost Redis, a local MinIO endpoint) sensible defaults.
      Leave secrets and the EDGAR details without defaults, so the app refuses to start when
      they're missing.
- [ ] Optional: add a computed property that builds the EDGAR User-Agent string as
      "Name email". The SEC rejects requests that don't send a contact in that header.

### 3. Provide a single way to get settings
- [ ] In the same file, write a small function that creates the settings object once and
      caches it (`functools.lru_cache`).
- [ ] Everywhere else, call that function. Don't create the settings object at import time.
      That way, tests can set environment variables and then clear the cache.

### 4. Write `.env.example`
- [ ] List every variable the class reads, using the exact names with the prefix.
- [ ] Use obvious fake values (`changeme`, `sk-placeholder`, `you@example.com`) or local
      defaults (`redis://localhost:6379/0`).
- [ ] Put a short comment above each group (database, cache, storage, LLM, EDGAR).
- [ ] Rule: whenever you add a field to the settings class, add it here in the same change.

### 5. Create your real `.env`
- [ ] Copy `.env.example` to `.env` and fill in the real values. Never stage it.

### 6. Update `.gitignore`
Already ignored: `.env`, `.venv`, `.cache`, `.mypy_cache`, `.ruff_cache`. Add:
- [ ] **Contract data:** `data/`. If you want the folder in the repo but never its contents,
      ignore `data/**` and allow back `data/.gitkeep` and `data/README.md`.
- [ ] **Model caches:** a `models/` folder if you download weights into the repo, plus any
      Hugging Face, sentence-transformers or torch cache folder you point at the project.
- [ ] **Generated PDFs:** `*.pdf` everywhere. If you later need a small, made-up PDF as a
      test fixture, allow just that path back with a `!tests/fixtures/...` line.
- [ ] **Other env files:** `.env.*` covers `.env.local`, `.env.prod` and so on. Then add
      `!.env.example` right after it, or the example file gets ignored too.

### 7. Add a secrets scanner to pre-commit (recommended)
- [ ] `detect-private-key` is already in your hooks, but it only catches PEM-style private
      keys, not API keys.
- [ ] Add **gitleaks** (or detect-secrets) as a hook in `.pre-commit-config.yaml`, so an API
      key pasted into code blocks the commit.

### 8. Write `tests/test_config.py`
- [ ] Use pytest's `monkeypatch` to set fake environment variables, clear the cached settings,
      and check that:
  - the values load correctly
  - a missing required secret raises a validation error
  - turning the settings into a string doesn't reveal any secret
- [ ] Make sure the tests never read your real `.env`: either change into a temporary folder,
      or point the settings at no env file during tests.

### 9. Make mypy happy
- [ ] Strict mode is on, so add the pydantic plugin under `[tool.mypy]` in `pyproject.toml`:
      `plugins = ["pydantic.mypy"]`. Without it, mypy flags pydantic models wrongly.

### 10. Check before committing
- [ ] `git status`: `.env` and anything under `data/` must not appear.
- [ ] `git check-ignore -v .env data/anything.pdf` should name the ignore rule behind each one.
- [ ] `git check-ignore -v .env.example` should print nothing, meaning it will be committed.
- [ ] `uv run pre-commit run --all-files` and `uv run pytest` both pass.
