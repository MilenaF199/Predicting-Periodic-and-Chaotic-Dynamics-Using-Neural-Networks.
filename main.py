"""Recursive forecasting of periodic and chaotic dynamical systems."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'BeetleTeamTriboliumDataArchive.xlsx'
OUT = ROOT / 'results'
SEED = 42
H_LOG = [1, 3, 5, 10, 20, 30]
H_LPA = [1, 3, 5, 10]
STAGES = ['L-stage', 'P-stage', 'A-stage']

#generate synthetic data 
def logistic_map(r, x0, n_steps):
    x = np.empty((n_steps + 1, 1))
    x[0, 0] = x0
    for n in range(n_steps):
        x[n+1] = r*x[n]*(1-x[n])
    return x

#convert data as (xn,xn+1)
def pairs(trajectories):
    return (np.concatenate([a[:-1] for a in trajectories]),
            np.concatenate([a[1:] for a in trajectories]))

#MLP for logistic and LPA model
def fit_models(train, system):
    X, y = pairs(train)
    if system == 'logistic_map':
        # Preserve the original logistic MLP settings.
        mlp = MLPRegressor(hidden_layer_sizes=(32,32), activation='tanh',
                           solver='adam', max_iter=1000, random_state=SEED,
                           early_stopping=True)
        return {name: make_pipeline(StandardScaler(), estimator).fit(X, y.ravel())
                for name, estimator in [('AR', LinearRegression()), ('MLP', mlp)]}
    # Test two hidden layers; preserve all other pilot settings.
    mlp = MLPRegressor(hidden_layer_sizes=(8,8), activation='tanh', solver='adam',
                       alpha=1.0, learning_rate_init=0.001, max_iter=10000,
                       tol=1e-6, n_iter_no_change=100, random_state=SEED)
    return {name: TransformedTargetRegressor(
                regressor=make_pipeline(StandardScaler(), estimator),
                transformer=StandardScaler()).fit(X, y)
            for name, estimator in [('VAR', LinearRegression()), ('MLP', mlp)]}

#Recursive prediction
def forecast(model, initial, steps, system):
    pred = np.asarray(initial, dtype=float).copy()
    history = [pred.copy()]
    for _ in range(steps):
        pred = np.asarray(model.predict(pred)).reshape(pred.shape)
        # Same physical bounds for both models within each system.
        pred = np.clip(pred, 0, 1) if system == 'logistic_map' else np.maximum(pred, 0)
        if not np.isfinite(pred).all():
            raise ValueError('Non-finite forecast')
        history.append(pred.copy())
    return np.stack(history)


def record(rows, system, regime, model, h, fold, actual, pred, origins):
    for i, origin in enumerate(origins):
        for j in range(actual.shape[1]):
            rows.append(dict(System=system, Regime=regime, Model=model,
                             Horizon=h, Fold=fold, Origin=origin,
                             Variable='x' if system=='logistic_map' else STAGES[j],
                             Actual=actual[i,j], Predicted=pred[i,j]))


def plot_trajectory(folder, regime, actual, predictions, labels, xlabel):
    fig, axes = plt.subplots(len(labels), 1, figsize=(9, 2.8*len(labels)), squeeze=False)
    for j, label in enumerate(labels):
        ax = axes[j,0]
        ax.plot(actual[:,j], label='Observed / exact', color='black', linewidth=1.8)
        for name, pred in predictions.items():
            ax.plot(pred[:,j], '--' if name=='MLP' else ':', label=name)
        ax.set_ylabel(label); ax.set_xlabel(xlabel); ax.grid(alpha=.25); ax.legend()
    fig.suptitle(f'{regime} regime'); fig.tight_layout()
    fig.savefig(folder/f'trajectory_{regime.lower()}.png', dpi=300); plt.close(fig)

#generate 100 initial conditions between 0.05 and 0.95
#generate 50 transitions
#then divide the trajectories 80/20
def logistic_experiment(rows):
    rng = np.random.default_rng(SEED)
    eval_initial = np.random.default_rng(123).uniform(.05,.95,30)
    folder = OUT/'logistic_map'
    for regime,r in [('Periodic',3.2),('Chaotic',4.0)]:
        trajectories = [logistic_map(r,x,50) for x in rng.uniform(.05,.95,100)]
        train_ids,test_ids = train_test_split(np.arange(100),test_size=.2,random_state=SEED)
        models = fit_models([trajectories[i] for i in train_ids], 'logistic_map')
        X,y = pairs([trajectories[i] for i in test_ids])
        holdout = []
        for name,model in models.items():
            p = forecast(model,X,1,'logistic_map')[1]
            err = p-y
            holdout.append(dict(Model=name, MAE=np.abs(err).mean(), RMSE=np.sqrt((err**2).mean())))
        pd.DataFrame(holdout).to_csv(folder/f'one_step_holdout_{regime.lower()}.csv',index=False)
        actual = np.stack([logistic_map(r,x,max(H_LOG)) for x in eval_initial],axis=1)
        example = {}
        for name,model in models.items():
            pred = forecast(model,eval_initial[:,None],max(H_LOG),'logistic_map')
            for h in H_LOG:
                record(rows,'logistic_map',regime,name,h,0,actual[h],pred[h],range(30))
            example[name] = forecast(model, np.array([[.23]]),30,'logistic_map')[:,0,:]
        plot_trajectory(folder,regime,logistic_map(r,.23,30),example,['x'],'Prediction step')
        print(f'Logistic {regime}: 80 training / 20 test trajectories')

#select the experiments accords article (7 periodic/6 chaotic experiments)
#with cpa(0.5 periodic/0.35 chaothic)
# ordenate ecah trajectory
# leave-one-replicate-out
# do the predictions
def tribolium_experiment(rows):
    d = pd.read_excel(DATA,sheet_name='Data Set 3')
    folder = OUT/'tribolium'
    for regime,treatment,cpa in [('Periodic',7,.50),('Chaotic',6,.35)]:
        subset = d[d.Treatment==treatment]
        if not np.allclose(subset.cpa,cpa) or not np.allclose(subset.mua,.96):
            raise ValueError('Unexpected treatment parameters')
        groups = list(subset.groupby('Replicate'))
        if len(groups)!=3: raise ValueError('Expected three replicates')
        trajectories=[]
        for rep,g in groups:
            g=g.sort_values('Week')
            a=g[STAGES].to_numpy(float)
            if len(a)!=41 or not np.all(np.diff(g.Week)==2) or not np.isfinite(a).all() or (a<0).any():
                raise ValueError(f'Invalid replicate {rep}')
            trajectories.append(a)
        # leave-one-replicate-out
        for held,(rep,_) in enumerate(groups):
            test=trajectories[held]
            models=fit_models([a for i,a in enumerate(trajectories) if i!=held],'tribolium')
            example={}
            for name,model in models.items():
                for h in H_LPA:
                    # All eligible origins at each horizon, as in the paper.
                    pred=forecast(model,test[:-h],h,'tribolium')[-1]
                    record(rows,'tribolium',regime,name,h,int(rep),test[h:],pred,range(len(test)-h))
                example[name]=forecast(model,test[:1],10,'tribolium')[:,0,:]
                if name=='MLP':
                    m=model.regressor_.named_steps['mlpregressor']
                    print(f'LPA {regime}, replicate {rep}: iterations={m.n_iter_}, loss={m.loss_:.6f}')
            # Fixed first replicate and first origin, not selected by accuracy.
            if held==0:
                plot_trajectory(folder,regime,test[:11],example,STAGES,'Prediction step (2 weeks)')

# metrics
def summarize(raw):
    raw=raw.copy()
    raw['AE']=(raw.Predicted-raw.Actual).abs()
    raw['SE']=(raw.Predicted-raw.Actual)**2
    keys=['System','Regime','Model','Horizon']
    summary=raw.groupby(keys,as_index=False).agg(MAE=('AE','mean'),MSE=('SE','mean'),N_values=('AE','size'))
    summary['RMSE']=np.sqrt(summary.pop('MSE'))
    summary.to_csv(OUT/'comparison'/'all_metrics.csv',index=False)
    raw.to_csv(OUT/'comparison'/'predictions.csv',index=False)
    folds=raw.groupby(keys+['Fold'],as_index=False).agg(MAE=('AE','mean'),MSE=('SE','mean'))
    folds['RMSE']=np.sqrt(folds.pop('MSE'))
    folds.to_csv(OUT/'comparison'/'fold_metrics.csv',index=False)
    for system,g in summary.groupby('System'):
        folder=OUT/system
        g.to_csv(folder/'metrics.csv',index=False)
        for metric in ['MAE','RMSE']:
            fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
            for ax,regime in zip(axes,['Periodic','Chaotic']):
                for name,m in g[g.Regime==regime].groupby('Model'):
                    ax.plot(m.Horizon,m[metric],marker='o',label=name)
                ax.set_title(regime); ax.set_xlabel('Prediction horizon'); ax.set_ylabel(metric); ax.grid(alpha=.25); ax.legend()
            fig.tight_layout(); fig.savefig(folder/f'{metric.lower()}_vs_horizon.png',dpi=300); plt.close(fig)
    print(summary.to_string(index=False))

#Main: first ejectute the logistic map
# then the LPA experiment 
# Group the results in both systems.
def main():
    if not DATA.is_file(): raise FileNotFoundError(f'Place the workbook here: {DATA}')
    for folder in ['logistic_map','tribolium','comparison']:
        (OUT/folder).mkdir(parents=True,exist_ok=True)
    rows=[]
    logistic_experiment(rows)
    tribolium_experiment(rows)
    summarize(pd.DataFrame(rows))
    print(f'Results saved in {OUT}')


if __name__=='__main__':
    main()
