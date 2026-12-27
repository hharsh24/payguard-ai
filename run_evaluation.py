"""Measure how well questions about the payments are answered.

    python run_evaluation.py                    the Gemini agent (needs a key in .env)
    python run_evaluation.py --system rules     the rule-based assistant, for comparison
    python run_evaluation.py --system search    does the guideline search find the right section?

Every answer is saved in evals/results as soon as it arrives. If the free limit runs out, run
the same command again later and it continues where it stopped.
"""

import argparse
import json

from payguard.agent import Agent, Toolbox
from payguard.assistant import Assistant, build_case
from payguard.guidelines import GuidelineSearch
from payguard.llm import Gemini, LLMError
from payguard.questions import RESULTS_DIR, build_questions, fingerprint, mark, summarise
from payguard.scoring import load_bundle


def answer_with_rules(bundle, question) -> dict:
    tx = bundle.scored.set_index("transaction_id", drop=False).loc[question.transaction]
    return {"answer": Assistant(bundle, build_case(bundle, tx)).answer(question.text)}


def answer_with_agent(llm, toolbox, question) -> dict:
    reply = Agent(llm, toolbox).ask(question.text)  # a new conversation for every question
    used = [lookup.tool for lookup in reply.lookups]
    return {"answer": reply.text, "tools": used, "unverified": reply.unverified,
            "right_tool": not question.tools or bool(set(used) & set(question.tools)),
            "named_source": not question.source or question.source in reply.sources,
            "tokens": reply.tokens}


def save(file, name: str, version: str, saved: dict) -> None:
    file.write_text(json.dumps({"system": name, "questions": version, "answers": saved},
                               indent=1, ensure_ascii=False), encoding="utf-8")


def report(name: str, questions, saved: dict) -> None:
    result = summarise(questions, saved)
    if result is None:
        return
    done, (low, high) = result["done"], result["range"]
    print(f"\n{name}: {result['right']} of {done} right ({result['right'] / done:.0%}, "
          f"likely range {low:.0%} to {high:.0%})")
    for group, (right, total) in result["groups"].items():
        print(f"  {group:<15}{right:>3} of {total}")
    if "right_tool" in result:
        print(f"  Used a right tool: {result['right_tool']} of {done}")
        print("  Answers with an ID or number that no lookup backs up: "
              f"{result['unverified']} of {done}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the PayGuard assistants.")
    parser.add_argument("--system", choices=["agent", "rules", "search"], default="agent")
    parser.add_argument("--model", help="another Gemini model")
    parser.add_argument("--limit", type=int, help="stop after this many new questions")
    args = parser.parse_args()
    try:
        bundle = load_bundle()
        questions = build_questions(bundle)
        if args.system == "search":
            search, wanted = GuidelineSearch(), [q for q in questions if q.source]
            ranks = [[s.id for s, _ in search.search(q.text)] for q in wanted]
            print(f"Right section first: {sum(r[:1] == [q.source] for q, r in zip(wanted, ranks))}"
                  f" of {len(wanted)}\nRight section in the top 3: "
                  f"{sum(q.source in r for q, r in zip(wanted, ranks))} of {len(wanted)}")
            return 0
        llm = Gemini(args.model) if args.system == "agent" else None
        toolbox = Toolbox(bundle) if llm else None
    except (FileNotFoundError, ValueError, LLMError) as error:
        print(error)
        return 1

    name = llm.name if llm else "rules"
    file, version = RESULTS_DIR / f"{name}.json", fingerprint(questions)
    saved = {}
    if file.exists():
        old = json.loads(file.read_text(encoding="utf-8"))
        if old["questions"] == version:
            saved = old["answers"] if llm else {}
        else:
            print("The questions or data changed, so the evaluation starts again.")
    for question in questions:
        if question.key in saved:  # the marking may have changed since
            saved[question.key]["right"] = mark(question, saved[question.key]["answer"])
    waiting = [q for q in questions if q.key not in saved][:args.limit]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for number, question in enumerate(waiting, start=1):
        try:
            result = (answer_with_agent(llm, toolbox, question) if llm
                      else answer_with_rules(bundle, question))
        except LLMError as error:
            print(f"\nStopped: {error}\nRun the same command later to continue.")
            break
        saved[question.key] = {"question": question.text, **result,
                               "right": mark(question, result["answer"])}
        save(file, name, version, saved)
        if llm:
            print(f"{number}/{len(waiting)} {'right' if saved[question.key]['right'] else 'WRONG'}"
                  f"  {question.text}")
    if saved:
        save(file, name, version, saved)
    report(name, questions, saved)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
