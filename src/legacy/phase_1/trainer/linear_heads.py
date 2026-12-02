"""Feature dictionaries and deterministic fitting for the two linear boundary heads."""

from fractions import Fraction
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from bert_layer import BERT_COLUMNS, EMBEDDING
from features import TEXT_FLAGS
from phase1_data import check
from syntax_layer import NUMERIC_SYNTAX, SYNTAX_ATTRIBUTES, SYNTAX_BINARY


REGULARIZATION = (0.001, 0.01, 0.1)
THRESHOLD_PERCENT = tuple(range(10, 91, 5))


def feature_schema(rows, *, with_syntax):
    bert = [f"bert_{side}_{dimension:03d}" for side in ("left", "right") for dimension in range(1, EMBEDDING + 1)]
    flags = list(TEXT_FLAGS)
    numeric = {}
    categories = {}
    if with_syntax:
        flags.extend(SYNTAX_BINARY)
        values = np.array([[row[name] for name in NUMERIC_SYNTAX] for row in rows], dtype=np.float64)
        for name, mean, std in zip(NUMERIC_SYNTAX, values.mean(axis=0), values.std(axis=0)):
            numeric[name] = {"mean": float(mean), "scale": float(std) if std > 0 else 1.0}
        for name in SYNTAX_ATTRIBUTES:
            categories[name] = sorted({v for row in rows for v in row[name]})
    columns = [*bert, *flags, *numeric, *(f"{k}={v}" for k, values in categories.items() for v in values)]
    return dict(columns=columns, flags=flags, numeric=numeric, categorical=categories)


def design_matrix(schema, rows, embeddings):
    check(embeddings.shape == (len(rows), BERT_COLUMNS), "Embedding rows do not match gap rows")
    matrix = np.zeros((len(rows), len(schema["columns"])), dtype=np.float64)
    matrix[:, :BERT_COLUMNS] = embeddings
    index = BERT_COLUMNS
    for name in schema["flags"]:
        matrix[:, index] = [row[name] for row in rows]
        index += 1
    for name, transform in schema["numeric"].items():
        matrix[:, index] = (np.asarray([row[name] for row in rows]) - transform["mean"]) / transform["scale"]
        index += 1
    for name, categories in schema["categorical"].items():
        codes = {value: index + i for i, value in enumerate(categories)}
        for i, row in enumerate(rows):
            for value in row[name]:
                if value in codes:
                    matrix[i, codes[value]] = 1.0
        index += len(categories)
    check(index == matrix.shape[1], "Feature schema changed shape")
    return matrix


def probabilities(matrix, weights):
    check(weights.shape == (matrix.shape[1] + 1,), "Malformed linear head")
    return expit(matrix @ weights[:-1] + weights[-1])


def fit_lbfgs(matrix, targets, penalty):
    n = len(targets)

    def objective(parameters):
        weights, intercept = parameters[:-1], parameters[-1]
        logits = matrix @ weights + intercept
        loss = (np.logaddexp(0, logits) - targets * logits).mean() + 0.5 * penalty * (weights @ weights)
        residual = expit(logits) - targets
        gradient = np.empty_like(parameters)
        gradient[:-1] = (matrix.T @ residual) / n + penalty * weights
        gradient[-1] = residual.mean()
        return loss, gradient

    result = minimize(objective, np.zeros(matrix.shape[1] + 1), jac=True, method="L-BFGS-B",
                      options={"maxiter": 2500, "maxcor": 20, "ftol": 1e-12, "gtol": 1e-7})
    check(result.success and np.isfinite(result.x).all(), f"L-BFGS failed: {result.message}")
    evidence = dict(l2=penalty, iterations=result.nit, evaluations=result.nfev, loss=float(result.fun),
                    inf_gradient=float(np.max(np.abs(result.jac))), status=str(result.message))
    return result.x, evidence


def calibrate(matrix, targets, training, calibration):
    train_x, train_y = matrix[training], targets[training]
    cal_x, cal_y = matrix[calibration], targets[calibration]
    best = None
    winner = None
    grid = []
    for penalty in REGULARIZATION:
        weights, result = fit_lbfgs(train_x, train_y, penalty)
        probabilities_cal = probabilities(cal_x, weights)
        trials = []
        for percent in THRESHOLD_PERCENT:
            threshold = percent / 100
            predicted = probabilities_cal > threshold
            tp = int(np.count_nonzero(predicted & (cal_y == 1)))
            fp = int(np.count_nonzero(predicted & (cal_y == 0)))
            fn = int(np.count_nonzero(~predicted & (cal_y == 1)))
            tn = len(cal_y) - tp - fp - fn
            score = Fraction(2 * tp, 2 * tp + fp + fn) if 2 * tp + fp + fn else Fraction(0)
            trial = dict(threshold=threshold, tp=tp, fp=fp, fn=fn, tn=tn, f1=float(score),
                         accuracy=(tp + tn) / len(cal_y))
            trials.append(trial)
            key = score, penalty, -abs(percent - 50), percent
            if best is None or key > best:
                best = key
                winner = (weights.copy(), dict(l2=penalty, **trial))
        grid.append(dict(**result, thresholds=trials))
    weights, chosen = winner
    return weights, chosen, grid
