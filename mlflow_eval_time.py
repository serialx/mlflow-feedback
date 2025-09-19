import time

import mlflow
from mlflow.entities import Feedback


@mlflow.trace
def predict_fn(question):
    time.sleep(10)
    answer = f"answer {question.split()[1]}"
    return answer


@mlflow.genai.scorer
def accuracy(inputs: dict[str, any], outputs: list[str], expectations: dict[str, any]):
    accuracy = 0.0
    if expectations["answer"] in "".join(outputs):
        accuracy = 1.0
    return Feedback(
        value=accuracy,
    )


def main():
    data = [
        {"inputs": {"question": "question 1"}, "expectations": {"answer": "answer 1"}},
        {"inputs": {"question": "question 2"}, "expectations": {"answer": "answer 2"}},
        {"inputs": {"question": "question 3"}, "expectations": {"answer": "answer 3"}},
    ]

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

    # This eval takes double the time because of:
    # mlflow.genai.utils.data_validation: Testing model prediction with the first sample in the dataset.
    print(f"Evaluation took {evaluation_time:.2f} seconds")
    print("Results:", results)


if __name__ == "__main__":
    main()
