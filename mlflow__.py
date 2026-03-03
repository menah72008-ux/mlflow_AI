import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler

def main():

    #  قراءة البيانات
    data = pd.read_csv("data.csv.csv")

    #  اختيار الأعمدة
    features = [
        "Revenue",
        "ProfitMargin",
        "GrowthRate",
        "ESG_Overall",
        "CarbonEmissions",
        "EnergyConsumption"
    ]

    target = "MarketCap"

    #  معالجة القيم الفارغة
    X = data[features].fillna(data[features].mean())
    y = data[target].fillna(data[target].mean())

    #  تقسيم البيانات
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    #  Scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    #  بدء تسجيل MLflow
    with mlflow.start_run():

        model = RandomForestRegressor(n_estimators=150, random_state=42)
        model.fit(X_train, y_train)

        #  التنبؤ
        y_pred = model.predict(X_test)

        #  التقييم
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        print("\nModel Performance:")
        print("R2 Score:", r2)
        print("RMSE:", rmse)

        # تسجيل في MLflow
        mlflow.log_param("n_estimators", 150)
        mlflow.log_metric("R2", r2)
        mlflow.log_metric("RMSE", rmse)
        mlflow.sklearn.log_model(model, "RandomForestModel")

        #  عرض أول 10 نتائج
        results = pd.DataFrame({
            "Actual_MarketCap": y_test.values,
            "Predicted_MarketCap": y_pred
        })

        print("\nFirst 10 Predictions:")
        print(results.head(10))

        #  حفظ النتائج
        results.to_csv("prediction_results.csv", index=False)
        print("\nResults saved to prediction_results.csv")

if __name__ == "__main__":
    main()