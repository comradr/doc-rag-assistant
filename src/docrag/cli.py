"""CLI для локального запуска RAG-ассистента: python -m docrag.cli "вопрос"."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .ingest import load_directory
from .qa import ExtractiveGenerator, GeminiGenerator, RagAssistant
from .retriever import HybridRetriever


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Локальный RAG-ассистент по корпоративным документам")
    ap.add_argument("question", help="Вопрос к базе документов")
    ap.add_argument("--docs", type=Path, default=Path(__file__).resolve().parents[2] / "docs_demo")
    ap.add_argument("--use-gemini", action="store_true", help="Использовать Gemini API (нужен GEMINI_API_KEY)")
    args = ap.parse_args()

    chunks = load_directory(args.docs)
    retriever = HybridRetriever(chunks)
    gen = GeminiGenerator() if args.use_gemini else ExtractiveGenerator()
    ans = RagAssistant(retriever, gen).ask(args.question)

    print(f"Статус: {'ОТВЕТ ПО ДОКУМЕНТАМ' if ans.grounded else 'ОТКАЗ (' + ans.reason + ')'}")
    print(ans.text)
    if ans.citations:
        print("\nИсточники:", "; ".join(ans.citations))


if __name__ == "__main__":
    main()
