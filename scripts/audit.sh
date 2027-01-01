#!/bin/sh
set -eu
export LENS_HOME="$PWD" AIRFLOW_HOME="$PWD/state/airflow" AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags" AIRFLOW__USAGE_DATA_COLLECTION__ENABLED=False
export AIRFLOW__CORE__EXECUTOR=LocalExecutor
state/orchestration/bin/airflow db migrate
state/orchestration/bin/python dags/catalog.py
