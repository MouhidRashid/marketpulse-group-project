from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime
import os

def collect():
    os.system("python collect_data.py")

def sentiment():
    os.system("python sentiment_analysis.py")

def dataset():
    os.system("python build_dataset.py")

def training():
    os.system("python train_models.py")

with DAG(
    dag_id="market_pipeline",
    start_date=datetime(2026,1,1),
    schedule="@daily",
    catchup=False
) as dag:

    t1 = PythonOperator(
        task_id="collect_data",
        python_callable=collect
    )

    t2 = PythonOperator(
        task_id="sentiment_analysis",
        python_callable=sentiment
    )

    t3 = PythonOperator(
        task_id="build_dataset",
        python_callable=dataset
    )

    t4 = PythonOperator(
        task_id="train_models",
        python_callable=training
    )

    t1 >> t2 >> t3 >> t4