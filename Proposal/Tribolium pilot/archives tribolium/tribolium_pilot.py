
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

# 1. Load experimental data

path = Path(__file__).with_name(
    "BeetleTeamTriboliumDataArchive.xlsx"
)

cols = ["L-stage", "P-stage", "A-stage"]

d3 = pd.read_excel(path, sheet_name="Data Set 3")
d6 = pd.read_excel(path, sheet_name="Data Set 6")

periodic = d3[d3["Treatment"] == 7]

horizons = [1, 3, 5, 10]

all_results = []

# 2. Evaluate each dynamical regime

for name, data in [
    ("Periodic", periodic),
    ("Chaotic", d6)
]:

    series = [
        g.sort_values("Week").head(41)
        for _, g in data.groupby("Replicate")
    ]

    assert len(series) == 3

    for g in series:
        assert len(g) == 41
        assert (np.diff(g["Week"]) == 2).all()
        assert not g[cols].isna().any().any()

    trajectories = [
        g[cols].to_numpy(float)
        for g in series
    ]

    print("\nREGIME:", name)

    scores = []

    # 3. Leave-one-replicate-out evaluation

    for held in range(3):

        train = [
            a for i, a in enumerate(trajectories)
            if i != held
        ]

        test = trajectories[held]

        X = np.concatenate([a[:-1] for a in train])
        y = np.concatenate([a[1:] for a in train])

        # Independent input and output scaling

        scaler_X = StandardScaler().fit(X)
        scaler_y = StandardScaler().fit(y)

        X_train = scaler_X.transform(X)
        y_train = scaler_y.transform(y)

        models = {
            "VAR": LinearRegression(),

            "MLP": MLPRegressor(
                hidden_layer_sizes=(8,),
                activation="tanh",
                solver="adam",
                alpha=1.0,
                learning_rate_init=0.001,
                max_iter=5000,
                tol=1e-6,
                n_iter_no_change=100,
                random_state=42
            )
        }

        # 4. Train models

        for label, model in models.items():

            model.fit(X_train, y_train)

            if label == "MLP":
                print(
                    f"Fold {held + 1}: "
                    f"Iterations = {model.n_iter_}, "
                    f"Loss = {model.loss_:.6f}"
                )

            # 5. Recursive forecasting

            for h in horizons:

                pred = test[:-max(horizons)].copy()

                for _ in range(h):

                    pred_scaled = model.predict(
                        scaler_X.transform(pred)
                    )

                    pred = scaler_y.inverse_transform(
                        pred_scaled
                    )

                    pred = np.maximum(0, pred)

                actual = test[h:h + len(pred)]

                err = pred - actual

                scores.append({
                    "model": label,
                    "h": h,
                    "fold": held,
                    "MAE": np.abs(err).mean(),
                    "MSE": (err ** 2).mean()
                })

    # 6. Aggregate results

    result = (
        pd.DataFrame(scores)
        .groupby(["model", "h"])[["MAE", "MSE"]]
        .mean()
    )

    result["RMSE"] = np.sqrt(result.pop("MSE"))

    print(result.round(2))

    result = result.reset_index()
    result["Regime"] = name

    all_results.append(result)

# 7. Save results

final_results = pd.concat(
    all_results,
    ignore_index=True
)

final_results.to_csv(
    "tribolium_pilot_results.csv",
    index=False
)

print("\nResults saved successfully.")
