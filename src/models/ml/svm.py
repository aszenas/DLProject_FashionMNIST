"""RBF-kernel Support Vector Machine for Fashion-MNIST."""

from sklearn.svm import SVC

DEFAULT_SEED = 42


def build_svm(
    *,
    C: float = 1.0,
    gamma: str | float = "scale",
    tol: float = 1e-3,
    max_iter: int = -1,
    cache_size: float = 1024,
    shrinking: bool = True,
    class_weight: str | dict | None = None,
    probability: bool = False,
    seed: int = DEFAULT_SEED,
) -> SVC:
    """Create a configurable RBF-kernel SVM.

    The defaults match the baseline in the SVM research documentation.

    Parameters:

    C:
        Inverse regularization strength. Lower values enforce stronger regularization.
    gamma:
        RBF kernel coefficient. Either "scale", "auto", or a numerical value.
    tol:
        Optimization stopping tolerance.
    max_iter:
        Maximum solver iterations; -1 means no iteration limit.
    cache_size:
        Kernel cache size in MB.
    shrinking:
        Enable the shrinking heuristic during optimization.
    class_weight:
        Optional weighting of classes.
    probability:
        Enable probability estimates at additional training cost.
    seed:
        Random seed for probability estimation when enabled.

    Returns:

    SVC
        An unfitted RBF-kernel Support Vector Classifier.
    """
    return SVC(
        kernel="rbf",
        C=C,
        gamma=gamma,
        tol=tol,
        max_iter=max_iter,
        cache_size=cache_size,
        shrinking=shrinking,
        class_weight=class_weight,
        probability=probability,
        random_state=seed,
    )
