"""
Shared evaluation for TypeGuard.                        Owner: Azizbek

Every model is tested with exactly the same rules, so the comparison is fair.
(Protocol from Killourhy & Maxion, 2009 – the CMU dataset paper.)

For each person ("the owner"):
  - train on the owner's first 200 passwords only
  - test on the owner's other 200 passwords  -> should be ACCEPTED
  - test on the first 5 passwords of every other person -> should be REJECTED

A detector gives each test password a score: higher = "looks less like the owner".

Metrics:
  FAR (False Acceptance Rate) = share of impostors wrongly let in
  FRR (False Rejection Rate)  = share of owner tries wrongly blocked
  EER (Equal Error Rate)      = the error where FAR = FRR. Lower is better.
"""
import numpy as np
from sklearn.metrics import roc_curve


def equal_error_rate(genuine_scores, impostor_scores):
    """Find the threshold where FAR and FRR are equal, and return that error."""
    y_true = np.r_[np.zeros(len(genuine_scores)), np.ones(len(impostor_scores))]
    scores = np.r_[genuine_scores, impostor_scores]
    # label 0 = owner, 1 = impostor. For every possible threshold, roc_curve gives:
    #   fpr = share of owner tries flagged as impostor  -> that is our FRR
    #   tpr = share of impostors caught                 -> so FAR = 1 - tpr
    frr, tpr, _ = roc_curve(y_true, scores)
    far = 1 - tpr
    i = np.argmin(np.abs(far - frr))
    return (far[i] + frr[i]) / 2


def evaluate(make_detector, X, subjects, n_train=200, n_impostor=5):
    """Run the full test for every person. Returns (mean EER, std of EER, EER per person)."""
    X = np.asarray(X, dtype=float)
    subjects = np.asarray(subjects)
    eers = {}
    for owner in np.unique(subjects):
        own = X[subjects == owner]
        train, genuine_test = own[:n_train], own[n_train:]
        impostor_test = np.vstack([X[subjects == s][:n_impostor]
                                   for s in np.unique(subjects) if s != owner])
        detector = make_detector()
        detector.fit(train)
        eers[owner] = equal_error_rate(detector.score(genuine_test),
                                       detector.score(impostor_test))
    values = np.array(list(eers.values()))
    return values.mean(), values.std(), eers
