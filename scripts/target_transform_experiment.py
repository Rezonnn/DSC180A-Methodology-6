"""Validation-first target-change experiment; run after `make features`.

Never tunes on test. Evaluates once after the chosen configuration is fixed.
Run: python scripts/target_transform_experiment.py
"""
import json
from pathlib import Path
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from src.config import PROCESSED, TARGET
from src.features import feature_columns
from src.train import temporal_split

def score(y, p):
    return {"r2": round(float(r2_score(y, p)),4), "mae": round(float(mean_absolute_error(y, p)),1)}

def main():
    df=pd.read_parquet(PROCESSED)
    train, valid, test = temporal_split(df)
    cols=feature_columns(df)
    def change(part):
        return part[TARGET]-part['cnt_lag_1']
    model=HistGradientBoostingRegressor(random_state=0, max_iter=300)
    model.fit(train[cols],change(train))
    # Model and hyperparameters are fixed before the held-out test evaluation.
    valid_pred=valid['cnt_lag_1'].to_numpy() + model.predict(valid[cols])
    validation=score(valid[TARGET],valid_pred)
    test_pred=test['cnt_lag_1'].to_numpy()+model.predict(test[cols])
    test_score=score(test[TARGET],test_pred)
    result={"target":"cnt - cnt_lag_1", "model":"hgb", "valid":validation,"test":test_score,
            "selection_note":"Validation inspected first; no model or hyperparameter tuning after test."}
    out=Path('reports/transformation.json');out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__ == '__main__': main()
