"""The example from the README. Needs the ``nli`` extra."""

from groundgauge import Evaluator

evaluator = Evaluator()
result = evaluator.evaluate(
    question="What is the capital of France?",
    answer="The capital of France is Berlin.",
    context="France is a European country. Its capital is Paris.",
)

print(result.score)
print(result.claims[0].label)
print(result.claims[0].explanation)
