from jev_aflow.benchmarks import extract_model_answer, extract_number, parse_digits


def test_extract_number_takes_the_last_number():
    assert extract_number("The total is 1,234.50 dollars") == 1234.5
    assert extract_number("x = -3, so the answer is 12") == 12.0
    assert extract_number("no digits here") is None


def test_extract_model_answer_prefers_the_last_boxed():
    text = r"so $x=\boxed{3}$, i.e. $\boxed{\frac{1}{2}}$."
    assert extract_model_answer(text) == r"\frac{1}{2}"


def test_extract_model_answer_falls_back_to_the_last_sentence():
    assert extract_model_answer("First we add. The answer is 7") == "The answer is 7"


def test_parse_digits():
    assert parse_digits("1,234") == 1234
    assert parse_digits("50\\%") == 0.5
    assert parse_digits("x+1") is None
