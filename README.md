# Lead Scoring ML Pipeline

## Overview

An end-to-end machine learning pipeline designed to score outbound leads based on historical engagement. The system trains, evaluates, and deploys a booking-probability model using production data to help sales teams prioritize high-intent leads.

## Architecture

**MySQL** --> **Feature Engineering** --> **Model Training** --> **Evaluation** --> **Joblib Persistence** → **Batch Inference**

## Features

  * **MySQL-backed Data Ingestion:** Direct connection to production lead databases.
  * **Temporal Anchoring:** Feature engineering that respects time-series integrity.
  * **Dual-Model Training:** Supports both Logistic Regression and Random Forest classifiers.
  * **Threshold-Aware Evaluation:** Metrics focused on business impact.
  * **Reproducible Environment:** Fully Dockerized for seamless deployment across environments.

## Tech Stack

  * **Language:** Python 3.11
  * **ML Framework:** scikit-learn
  * **Data Processing:** pandas
  * **Database:** MySQL
  * **DevOps:** Docker, joblib

## How to Run (Docker)

Ensure your database credentials are set correctly in your environment variables.

```bash
# Build the image
docker build -t lead-scoring-ml .

# Run the pipeline
docker run --rm \
  -e DB_HOST=host.docker.internal \
  -e DB_USER=root \
  -e DB_PASSWORD=yourpassword \
  -e DB_NAME=lead_gen \
  lead-scoring-ml
```

## Output

The inference pipeline generates a scored list of leads with the following schema:

| lead\_id | booking\_probability | predicted\_label |
| :--- | :--- | :--- |
| `UUID` | `0.87` | `1` |
