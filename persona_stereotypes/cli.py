from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List
from datetime import datetime

from .config import load_anthropic_config, load_env, load_openai_config
from .data_appendix import build_data_appendix, rough_token_estimate
from .llm import generate_personas
from .schema import PersonasOutput
from .images import generate_persona_images
from .report import render_personas_markdown


def _read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def cmd_generate(args: argparse.Namespace) -> int:
    project_root = Path(__file__).resolve().parents[1]
    load_env(project_root)
    cfg = load_anthropic_config()

    csv_paths = [Path(p) for p in args.data]
    for p in csv_paths:
        if not p.exists():
            raise FileNotFoundError(str(p))

    prompt_path = Path(args.prompt)
    if not prompt_path.is_absolute():
        # make it robust to being run from outside the repo root
        prompt_path = (project_root / prompt_path).resolve()
    prompt_text = _read_text_file(prompt_path)

    id_column = args.id_column

    def run_one(csvs: list[Path], out_path: Path) -> int:
        appendix = build_data_appendix(csvs, id_column=id_column)
        appendix_json = json.dumps(appendix, ensure_ascii=False)
        approx_tokens = rough_token_estimate(prompt_text) + rough_token_estimate(appendix_json)
        if approx_tokens > 160_000:
            print(
                f"Warning: prompt+data is roughly ~{approx_tokens:,} tokens. "
                "This may exceed model context and fail."
            )

        raw = generate_personas(
            cfg=cfg,
            prompt_text=prompt_text,
            data_appendix=appendix,
            max_personas=args.max_personas,
        )

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as e:
            # Save raw output for debugging / prompt iteration.
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            debug_path = out_path.parent / f"raw_response_{out_path.stem}_{ts}.txt"
            _ensure_parent_dir(debug_path)
            debug_path.write_text(raw, encoding="utf-8")
            raise RuntimeError(
                "Model did not return valid JSON. "
                f"Saved raw output to {debug_path}. "
                "Try re-running; tool-structured output should now prevent this."
            ) from e

        validated = PersonasOutput.model_validate(parsed)

        _ensure_parent_dir(out_path)
        out_path.write_text(
            json.dumps(validated.model_dump(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {len(validated.personas)} persona(s) to {out_path}")
        return 0

    if args.per_file:
        out_dir = Path(args.out_dir)
        if not out_dir.is_absolute():
            out_dir = (project_root / out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        rc = 0
        for p in csv_paths:
            per_out = out_dir / f"personas_{p.stem}.json"
            rc = run_one([p], per_out) or rc
            if args.pause_seconds > 0:
                import time

                time.sleep(float(args.pause_seconds))
        return rc

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = (project_root / out_path).resolve()
    return run_one(csv_paths, out_path)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="persona-stereotypes")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="Generate personas from CSV data")
    g.add_argument(
        "--data",
        nargs="+",
        required=True,
        help="Paths to CSV files (typically three)",
    )
    g.add_argument(
        "--prompt",
        default="prompts/persona_prompt.txt",
        help="Prompt text file",
    )
    g.add_argument(
        "--out",
        default="outputs/personas.json",
        help="Output JSON path",
    )
    g.add_argument(
        "--id-column",
        default="transcript_id",
        help="Column to use as the row_id for citations (default: transcript_id)",
    )
    g.add_argument(
        "--per-file",
        action="store_true",
        help="Run one LLM call per CSV file (recommended for large files)",
    )
    g.add_argument(
        "--out-dir",
        default="outputs",
        help="Output directory used with --per-file",
    )
    g.add_argument(
        "--pause-seconds",
        type=float,
        default=0.0,
        help="Optional sleep between per-file runs (used with --per-file)",
    )
    g.add_argument(
        "--model",
        default=None,
        help="(Optional) Override model (also available via ANTHROPIC_MODEL)",
    )
    g.add_argument(
        "--max-personas",
        type=int,
        default=5,
        help="Maximum number of personas to generate",
    )
    g.set_defaults(func=cmd_generate)

    im = sub.add_parser("images", help="Generate persona images from outputs JSON")
    im.add_argument(
        "--in",
        dest="input_json",
        nargs="+",
        help="One or more personas_*.json files (relative to repo root is OK)",
    )
    im.add_argument(
        "--all-outputs",
        action="store_true",
        help="Generate images for all outputs/personas_*.json files",
    )
    im.add_argument(
        "--out-dir",
        default="images",
        help="Directory to write images into",
    )
    im.add_argument(
        "--size",
        default="1024x1024",
        help="Image size (e.g. 1024x1024)",
    )
    im.add_argument(
        "--style",
        default="",
        help="Optional style preamble prepended to each prompt",
    )

    def cmd_images(args: argparse.Namespace) -> int:
        project_root = Path(__file__).resolve().parents[1]
        load_env(project_root)
        cfg = load_openai_config()

        in_paths: list[Path] = []
        if args.all_outputs:
            in_paths = sorted((project_root / "outputs").glob("personas_*.json"))
        else:
            if not args.input_json:
                raise RuntimeError("Provide --in <file...> or use --all-outputs")
            for raw in args.input_json:
                pth = Path(raw)
                if not pth.is_absolute():
                    pth = (project_root / pth).resolve()
                if not pth.exists():
                    raise FileNotFoundError(str(pth))
                in_paths.append(pth)

        if not in_paths:
            raise RuntimeError("No input JSON files found.")

        out_dir = Path(args.out_dir)
        if not out_dir.is_absolute():
            out_dir = (project_root / out_dir).resolve()

        total = 0
        for in_path in in_paths:
            # Put images under a subfolder named after the input file stem.
            per_out_dir = out_dir / in_path.stem

            res = generate_persona_images(
                cfg=cfg,
                personas_json_path=in_path,
                out_dir=per_out_dir,
                size=str(args.size),
                style_preamble=str(args.style),
            )
            total += len(res)
            print(f"Wrote {len(res)} image(s) to {per_out_dir}")

        print(f"Total images written: {total}")
        return 0

    im.set_defaults(func=cmd_images)

    rep = sub.add_parser("report", help="Create a markdown report from persona outputs")
    rep.add_argument(
        "--out",
        default="personas.md",
        help="Markdown output path",
    )
    rep.add_argument(
        "--outputs",
        nargs="*",
        default=None,
        help="Optional list of outputs/personas_*.json files. If omitted, uses all outputs/personas_*.json.",
    )

    def cmd_report(args: argparse.Namespace) -> int:
        project_root = Path(__file__).resolve().parents[1]

        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = (project_root / out_path).resolve()

        if args.outputs:
            outs: list[Path] = []
            for raw in args.outputs:
                pth = Path(raw)
                if not pth.is_absolute():
                    pth = (project_root / pth).resolve()
                if not pth.exists():
                    raise FileNotFoundError(str(pth))
                outs.append(pth)
        else:
            outs = sorted((project_root / "outputs").glob("personas_*.json"))
        if not outs:
            raise RuntimeError("No persona outputs found under outputs/personas_*.json")

        md = render_personas_markdown(project_root=project_root, outputs=outs)
        out_path.write_text(md, encoding="utf-8")
        print(f"Wrote report to {out_path}")
        return 0

    rep.set_defaults(func=cmd_report)

    return p


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "model", None):
        # allow CLI override without requiring extra config objects
        import os

        os.environ["ANTHROPIC_MODEL"] = str(args.model)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

