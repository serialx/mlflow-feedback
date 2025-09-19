import asyncio
import time

import agents
import mlflow
from mlflow.entities import Feedback

agent = agents.Agent(
    name="test-agent",
    instructions="Answer 'question 1' as 'answer 1', etc.",
    model="litellm/anthropic/claude-sonnet-4-20250514",
)


async def real_predict(question):
    result = await agents.Runner.run(agent, input=question)
    return result.final_output


@mlflow.trace
def predict_fn(question):
    return asyncio.run(real_predict(question))


async def real_accuracy(question, expected_answer, outputs):
    if expected_answer in "".join(outputs):
        return 1.0
    return 0.0


@mlflow.genai.scorer
def accuracy(inputs: dict[str, any], outputs: list[str], expectations: dict[str, any]):
    """Use judge agent to evaluate accuracy across multiple agent responses."""
    # Run evaluation asynchronously
    accuracy_score = asyncio.run(
        real_accuracy(inputs["question"], expectations["answer"], outputs)
    )
    return Feedback(
        value=accuracy_score,
    )


def main():
    data = [
        {"inputs": {"question": "question 1"}, "expectations": {"answer": "answer 1"}},
        {"inputs": {"question": "question 2"}, "expectations": {"answer": "answer 2"}},
    ] * 50

    # this code eventually results in Too Many Open Files error

    for i in range(0, 10):
        start_time = time.time()
        results = mlflow.genai.evaluate(
            data=data,
            predict_fn=predict_fn,
            scorers=[
                accuracy,
            ],
        )
        end_time = time.time()
        evaluation_time = end_time - start_time

        print(f"Evaluation took {evaluation_time:.2f} seconds")
        print("Results:", results)


if __name__ == "__main__":
    main()
