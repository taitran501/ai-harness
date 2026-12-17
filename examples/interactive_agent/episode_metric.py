"""Toy metric for exercising the harness with per-episode scores."""


def evaluate(truth, predictions):
    scores = {
        str(i): float(len(calls) == int(label))
        for i, label, calls in zip(truth.id, truth.label, predictions["pred_calls"], strict=True)
    }
    return {"primary_score": sum(scores.values()) / len(scores), "episode_scores": scores}
