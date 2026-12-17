import asyncio

from jev_aflow.benchmarks import score_drop, score_gsm8k, score_hotpotqa


def test_gsm8k_compares_the_last_number(canned):
    row = {"question": "2 + 2?", "answer": "4"}
    assert asyncio.run(score_gsm8k(row, canned("It is 4.")))[0] == 1.0
    score, _, log = asyncio.run(score_gsm8k(row, canned("It is 5.")))
    assert score == 0.0 and log.extracted_output == 5.0


def test_hotpotqa_gives_the_workflow_context_and_question(canned):
    row = {
        "question": "Capital of France?",
        "answer": "Paris",
        "context": [["France", ["Paris is the capital.", " It is large."]]],
    }
    seen = []

    async def run(problem):
        seen.append(problem)
        return "paris", 0.5

    assert asyncio.run(score_hotpotqa(row, run))[0] == 1.0
    assert seen == [
        "Context: Paris is the capital.  It is large.\n\nQuestion: Capital of France?\n\nAnswer:"
    ]
    score, _, log = asyncio.run(score_hotpotqa(row, canned("Lyon")))
    assert score == 0.0 and log.question == "Capital of France?"


def test_drop_takes_the_best_answer_and_output_part(canned):
    row = {"context": "Passage: ... Question: who?", "ref_text": "Ann|Ann Lee"}
    assert asyncio.run(score_drop(row, canned("Bob | ann lee")))[0] == 1.0
    score, _, log = asyncio.run(score_drop(row, canned("Bob")))
    assert score == 0.0 and log.right_answer == "Ann|Ann Lee"
