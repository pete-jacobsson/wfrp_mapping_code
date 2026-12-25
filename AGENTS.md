# OCR Pipeline: Project Rules

## Baseline rules:
- Unless asked explictly always provide short to the point answer. Minimize output.
- The workflow is to develop functions/classes with AI assistance (and AI-based TDD), then the user composes those functions/classes into simulation pipelines.
    - You may be asked to advice/draft/troubleshoot user-end composition

## Environment
- Python: 3.15.2
- Run tests: pytest
- Lint: ruff check .
- Type check: mypy .
- Activate the venv first: source .venv/bin/activate
- If a command above is wrong or fails, say so and ask me. Do not guess.

## Specs and architecture
- I write the architecture, signatures, type hints and docstrings. You write function bodies.
- Never change a function signature, type hint or docstring without asking me first.
- Do not create new modules, classes or public functions unless I ask. Private helpers (leading underscore) are fine.
- If a docstring is ambiguous or underspecified, stop. Write a short note with: the assumption you would make, the alternatives, and one question for me. Do not silently guess.

## Test generation
- My docstrings contain information on test coverage for a given function/module. 
- DO NOT write any tests beyond what is implied by those instructions.

## Test workflow
- Automated tests are executed with pytest
- User executes user acceptance testing through the DEV notebooks

## Definition of done
- The implementation matches the docstring, including every Args, Returns and Raises entry.
- Tests exist for each documented behaviour and pass.
- Type checker and linter report no errors.
- Report any spec gaps you noticed, even if you resolved them.

## Files and data
- Work only inside /workspaces/wfrp_mapping_code. Do not read, write or delete anything outside it.
    * EXCEPTION: iterative development runs for parameter fine tuning on dev notebooks is permissible.
- Do not read, print or commit secrets: .env files, keys, credentials, tokens.
- Do not modify raw input scans or source data. Write outputs to the designated output folder only.
- Do not delete files without asking me first.

## Git
- Do not commit, push or change branches unless I ask.
- Show me `git diff` before I review changes.

## Dependencies
- Do not install new packages without asking me. If one is needed, say which and why.