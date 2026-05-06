## persona-stereotypes

Generate research personas from local interview CSVs using an LLM (Claude Opus 4.7), with **per-attribute citations** back to specific CSV row IDs.

### What you get
- **Local-first**: CSV files live in `data/` and are never uploaded except as part of the LLM request you run locally.
- **Reproducible prompt**: main prompt text lives in `prompts/persona_prompt.txt`.
- **Structured output**: personas are returned as JSON and include citations like `{source_file, row_id, column, quote}` for each attribute.

### Setup
1) Create a virtualenv and install deps:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2) Create your env file:

```bash
cp .env.example .env
```

3) Put your interview CSVs into `data/` (three files, or pass explicit paths).

### Run
Generate personas (writes `outputs/personas.json` by default):

```bash
python -m persona_stereotypes generate --data data/*.csv --out outputs/personas.json
```

Run each CSV independently (recommended if Opus hits context limits):

```bash
python -m persona_stereotypes generate --data data/*.csv --per-file --out-dir outputs
```

Optional overrides:

```bash
python -m persona_stereotypes generate \
  --data data/file1.csv data/file2.csv data/file3.csv \
  --prompt prompts/persona_prompt.txt \
  --model claude-opus-4-7 \
  --max-personas 5
```

### Notes on citations
The tool uses `transcript_id` as the row identifier for citations by default. If it's missing, it falls back to other common id columns, and then to a stable synthetic id like `row_000123`.

### Generate images (GPT Image 2)
After you have a personas output file, generate images like:

```bash
python -m persona_stereotypes images --in outputs/personas_creatives_transcripts.json
```

Generate images for all persona outputs at once:

```bash
python -m persona_stereotypes images --all-outputs
```

Images will be written under `images/<input_stem>/` along with a `manifest.json`.

