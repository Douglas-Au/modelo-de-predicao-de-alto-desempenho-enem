"""Definição do pré-processamento, dos modelos e dos espaços de busca."""
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from config import ATRIBUTOS, SEED


def preprocessador() -> ColumnTransformer:
    """Ausente vira a categoria 'Ausente'; depois one-hot.

    - handle_unknown='ignore': categoria nunca vista (na aplicação) vira vetor nulo.
    - min_frequency=20: categorias raríssimas são agrupadas, reduzindo ruído.
    Tudo fica dentro do Pipeline, então é ajustado só no treino de cada fold
    (sem vazamento) e reaplicado igual na aplicação.
    """
    categoricas = Pipeline([
        ("imputar", SimpleImputer(strategy="constant", fill_value="Ausente")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=20, sparse_output=True)),
    ])
    return ColumnTransformer([("cat", categoricas, ATRIBUTOS)])


def pipeline(estimador) -> Pipeline:
    return Pipeline([("prep", preprocessador()), ("modelo", estimador)])


def catalogo():
    """Nome -> (estimador base, espaço de busca ou None)."""
    return {
        "Dummy (prior)": (DummyClassifier(strategy="prior"), None),
        "Regressão Logística": (
            LogisticRegression(max_iter=3000, class_weight="balanced", solver="lbfgs"),
            {"modelo__C": loguniform(1e-3, 10)},
        ),
        "LightGBM": (
            LGBMClassifier(objective="binary", class_weight="balanced",
                           random_state=SEED, n_jobs=-1, verbose=-1),
            {
                "modelo__n_estimators": randint(200, 800),
                "modelo__learning_rate": loguniform(0.02, 0.2),
                "modelo__num_leaves": randint(15, 127),
                "modelo__min_child_samples": randint(20, 300),
                "modelo__subsample": uniform(0.6, 0.4),
                "modelo__subsample_freq": [1],
                "modelo__colsample_bytree": uniform(0.4, 0.6),
                "modelo__reg_lambda": loguniform(1e-3, 10),
            },
        ),
        "MLP": (
            MLPClassifier(early_stopping=True, validation_fraction=0.1,
                          n_iter_no_change=8, max_iter=200, random_state=SEED),
            {
                "modelo__hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64)],
                "modelo__alpha": loguniform(1e-5, 1e-2),
                "modelo__learning_rate_init": loguniform(1e-4, 3e-3),
                "modelo__batch_size": [256, 512],
            },
        ),
    }
