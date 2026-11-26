import mlflow

mlflow.set_experiment("handwriting-to-latex")
with mlflow.start_run(run_name="day1-sanity"):
    mlflow.log_param("model", "pix2tex")
    mlflow.log_param("test_input", "quadratic formula, printed")
    mlflow.log_metric("exact_match", 1.0)