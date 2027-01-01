# Chicago 311 resolution times

**Group work · University of Chicago**

This was a collaborative course project. Results and code reflect the team's work and are not solely mine.

Our team studied service request resolution times with PySpark, weather and neighborhood data. The function below checks prediction errors in days. It relies on NumPy as np and Spark SQL functions col, avg and sum. Use a nonempty dataset with variable outcomes.

### Original source excerpt

From `311_Request_Resolution_EDA.ipynb`. This excerpt is for review, not a standalone program. The summary was prepared with AI assistance.

```python
def calculate_metrics_manual(predictions, label_col="RESOLUTION_TIME_DAYS", pred_col="prediction"):
    """Manually calculate metrics to ensure accuracy"""
    errors = predictions \
        .withColumn("error", col(label_col) - col(pred_col)) \
        .withColumn("abs_error", abs(col("error"))) \
        .withColumn("squared_error", col("error") * col("error"))
    
    mae = errors.agg(avg("abs_error")).collect()[0][0]
    rmse = np.sqrt(errors.agg(avg("squared_error")).collect()[0][0])
    
    # R² calculation
    mean_actual = errors.agg(avg(label_col)).collect()[0][0]
    ss_res = errors.agg(sum(col("squared_error"))).collect()[0][0]
    ss_tot = errors.agg(sum((col(label_col) - mean_actual) ** 2)).collect()[0][0]
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    return mae, rmse, r2
```
