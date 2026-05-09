"""RAGAS evaluation entry point."""

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from datasets import Dataset
from langchain_core.messages import HumanMessage, SystemMessage
from ragas import evaluate
from ragas.metrics import answer_relevancy, context_precision, faithfulness

from app.agents.llms import get_chat_model
from app.retrieval.retriever import retrieve

SYSTEM_PROMPT = """Answer the question using only the supplied contexts.
If the contexts are insufficient, say that the answer is not in the documents.
Cite sources inline when possible."""


def load_eval_rows(dataset_path: Path) -> list[dict[str, str]]:
    """Load evaluation rows from JSON.

    Args:
        dataset_path: Path to a JSON file containing evaluation examples.

    Raises:
        ValueError: If no usable examples are found.

    Returns:
        list[dict[str, str]]: Evaluation examples.
    """

    rows: list[dict[str, str]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    usable_rows = [
        row
        for row in rows
        if row.get("question")
        and row.get("ground_truth")
        and not row["ground_truth"].startswith("Replace this")
    ]
    if not usable_rows:
        raise ValueError(
            "No completed eval rows found. Replace placeholder ground_truth values "
            "in eval_dataset.json before running evaluation."
        )
    return usable_rows


async def answer_question(question: str, contexts: list[str]) -> str:
    """Generate an answer for one evaluation question.

    Args:
        question: Evaluation question.
        contexts: Retrieved contexts.

    Returns:
        str: Generated answer.
    """

    model = get_chat_model(streaming=False)
    context_block = "\n\n".join(contexts) or "No context found."
    response = await model.ainvoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=f"Contexts:\n{context_block}\n\nQuestion:\n{question}"
            ),
        ]
    )
    return str(response.content)


async def build_ragas_dataset(
    rows: list[dict[str, str]],
    default_user_id: str,
    k: int,
) -> Dataset:
    """Build a RAGAS dataset from evaluation examples.

    Args:
        rows: Evaluation examples.
        default_user_id: User namespace to use when a row omits user_id.
        k: Number of contexts to retrieve per question.

    Returns:
        Dataset: Hugging Face dataset in RAGAS format.
    """

    records: list[dict[str, Any]] = []
    for row in rows:
        question = row["question"]
        user_id = row.get("user_id") or default_user_id
        chunks = retrieve(question, user_id=user_id, k=k)
        contexts = [chunk.text for chunk in chunks]
        answer = await answer_question(question, contexts)
        records.append(
            {
                "question": question,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": row["ground_truth"],
            }
        )
    return Dataset.from_list(records)


async def run_eval(dataset_path: Path, user_id: str, k: int) -> None:
    """Run RAGAS metrics and print results.

    Args:
        dataset_path: Path to evaluation dataset.
        user_id: Default user namespace for retrieval.
        k: Number of chunks to retrieve per question.
    """

    rows = load_eval_rows(dataset_path)
    dataset = await build_ragas_dataset(rows, default_user_id=user_id, k=k)
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
    )
    print(result)


def build_parser() -> argparse.ArgumentParser:
    """Create the evaluation CLI parser.

    Returns:
        argparse.ArgumentParser: Parser for eval command arguments.
    """

    parser = argparse.ArgumentParser(description="Run AskMyDocs RAGAS evaluation.")
    parser.add_argument(
        "--dataset",
        default="eval/eval_dataset.json",
        help="Path to eval dataset JSON.",
    )
    parser.add_argument("--user", default="demo", help="Default user namespace.")
    parser.add_argument("--k", type=int, default=4, help="Retrieved contexts per query.")
    return parser


def main() -> None:
    """Run the evaluation CLI."""

    parser = build_parser()
    args = parser.parse_args()
    asyncio.run(run_eval(Path(args.dataset), user_id=args.user, k=args.k))


if __name__ == "__main__":
    main()
