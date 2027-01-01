"""Weekly offline audit of the installed index, held-out queries and API behavior."""

from datetime import UTC, datetime, timedelta

from airflow.sdk import dag, task


@dag(
    schedule="@weekly",
    start_date=datetime(2026, 1, 1, tzinfo=UTC),
    catchup=False,
    max_active_runs=1,
    default_args={
        "retries": 1,
        "retry_delay": timedelta(seconds=15),
        "execution_timeout": timedelta(minutes=6),
    },
)
def recall_audit():
    @task
    def execute(env: str, argv: list[str]):
        import os
        import subprocess
        from pathlib import Path

        root = Path(os.environ["LENS_HOME"])
        subprocess.run([str(root / env / "bin/python"), *argv], check=True, cwd=root)

    checked = execute.override(task_id="verify_release")(".venv", ["scripts/verify.py"])
    parquet = execute.override(task_id="spark_quality_marts")(
        "state/orchestration", ["scripts/warehouse.py"]
    )
    smoke = execute.override(task_id="regression")(".venv", ["-m", "pytest", "-q"])
    checked >> parquet >> smoke


audit = recall_audit()
if __name__ == "__main__":
    if audit.test().state != "success":
        raise SystemExit("Release audit failed")
