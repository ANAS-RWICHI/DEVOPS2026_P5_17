import mlflow
from mlflow.tracking import MlflowClient

from src import promote


def test_production_alias_only_moves_to_a_better_model(tmp_path, monkeypatch):
    uri = f"sqlite:///{(tmp_path / 'registry.db').as_posix()}"
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    experiment = client.create_experiment("promotion-test", (tmp_path / "artifacts").as_uri())
    model_name = "forecast"
    client.create_registered_model(model_name)
    monkeypatch.setattr(promote, "MlflowClient", lambda: client)
    monkeypatch.setattr(promote, "tracking_uri", lambda: uri)
    monkeypatch.setattr(promote, "RUN_JSON", tmp_path / "run.json")
    monkeypatch.setattr(promote, "METRICS_JSON", tmp_path / "metrics.json")
    monkeypatch.setattr(promote, "PROMOTION_JSON", tmp_path / "promotion.json")
    monkeypatch.setattr(
        promote, "load_params", lambda: {"promote": {"max_rmse": 10.0, "min_improvement": 0.0}}
    )

    def evaluate_candidate(rmse):
        run = client.create_run(experiment)
        client.log_metric(run.info.run_id, "test_rmse", rmse)
        version = client.create_model_version(
            model_name, f"{run.info.artifact_uri}/model", run_id=run.info.run_id
        )
        promote.write_json(
            promote.RUN_JSON, {"model_name": model_name, "model_version": version.version}
        )
        promote.write_json(promote.METRICS_JSON, {"rmse": rmse})
        promote.main()
        return version.version, promote.read_json(promote.PROMOTION_JSON)

    previous_tracking_uri = mlflow.get_tracking_uri()
    try:
        first, result = evaluate_candidate(8.0)
        assert result["promoted"] is True
        assert client.get_model_version_by_alias(model_name, "production").version == first

        better, result = evaluate_candidate(7.0)
        assert result["promoted"] is True
        assert client.get_model_version_by_alias(model_name, "production").version == better

        worse, result = evaluate_candidate(9.0)
        assert result["promoted"] is False
        assert result["previous_production_version"] == better
        assert client.get_model_version_by_alias(model_name, "production").version == better
        assert client.get_model_version(model_name, worse).tags["promotion"] == "rejected"
    finally:
        mlflow.set_tracking_uri(previous_tracking_uri)
