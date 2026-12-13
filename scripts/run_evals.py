"""Офлайн-оценка RAG: точность поиска источника + 0 галлюцинаций на вопросах вне базы."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from docrag.ingest import load_directory  # noqa: E402
from docrag.qa import RagAssistant  # noqa: E402
from docrag.retriever import HybridRetriever  # noqa: E402


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    chunks = load_directory(ROOT / "docs_demo")
    assistant = RagAssistant(HybridRetriever(chunks))
    cases = json.loads((ROOT / "evals" / "qa_cases.json").read_text(encoding="utf-8"))

    decision_ok = 0
    src_total = src_ok = 0
    hallucinations = 0

    for c in cases:
        ans = assistant.ask(c["q"])
        ok = ans.grounded == c["expect_grounded"]
        decision_ok += ok
        if c["expect_grounded"]:
            src_total += 1
            hit_src = ans.citations[0].split(" — ")[0] if ans.citations else None
            if hit_src == c["source"]:
                src_ok += 1
            else:
                print(f"SOURCE MISS: {c['q']!r} нужен {c['source']}, получили {hit_src}")
        elif ans.grounded:
            hallucinations += 1
            print(f"HALLUCINATION: {c['q']!r} -> {ans.citations[:1]}")

    acc = decision_ok / len(cases)
    src_acc = src_ok / src_total
    print(f"\nGrounded vs Refusal: {decision_ok}/{len(cases)} = {acc:.0%}")
    print(f"Точность источника (top-1 файл): {src_ok}/{src_total} = {src_acc:.0%}")
    print(f"Галлюцинации (ответ на вопрос вне документов): {hallucinations}")
    return 0 if acc >= 0.9 and src_acc >= 0.9 and hallucinations == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
