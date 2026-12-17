import mlflow
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient
from sklearn.dummy import DummyRegressor

from src.api import main as api


def test_reload_serves_previous_model_after_rollback(tmp_path, monkeypatch):
    previous_uri = mlflow.get_tracking_uri()
    uri = f"sqlite:///{(tmp_path / 'registry.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", uri)
    model_name = "forecast-rollback-test"
    monkeypatch.setattr(api, "MODEL_NAME", model_name)
    monkeypatch.setattr(api, "MODEL_PKL", tmp_path / "missing-fallback.pkl")
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    client.create_registered_model(model_name)

    def register_constant(value):
        model = DummyRegressor(strategy="constant", constant=value)
        model.fit([[0.0] * len(api.COLUMNS)], [value])
        path = tmp_path / f"model-{value}"
        mlflow.sklearn.save_model(model, str(path), pip_requirements=[])
        return client.create_model_version(model_name, path.as_uri()).version

    older = register_constant(10)
    newer = register_constant(20)
    client.set_registered_model_alias(model_name, "production", newer)
    payload = {"store": 1, "item": 3, "date": "2018-01-15", "history": [30] * 28}
    source = f"models:/{model_name}@production"

    previous_uri = mlflow.get_tracking_uri()
    try:
        with TestClient(api.app) as http:
            before = http.post("/predict", json=payload)
            assert before.status_code == 200
            assert before.json() == {"prediction": 20.0, "model_source": source}

            client.set_registered_model_alias(model_name, "production", older)
            assert client.get_model_version_by_alias(model_name, "production").version == older
            reload_response = http.post("/reload")
            assert reload_response.status_code == 200
            assert reload_response.json() == {"model_source": source}

            after = http.post("/predict", json=payload)
            assert after.status_code == 200
            assert after.json() == {"prediction": 10.0, "model_source": source}
    finally:
        mlflow.set_tracking_uri(previous_uri)
