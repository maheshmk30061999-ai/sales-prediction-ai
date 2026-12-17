"""Recompute held-out regression metrics from the repository's prediction export."""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df=pd.read_csv("test_predictions.csv",parse_dates=["Date"])
assert df[["Store","Date","Sales","Predicted_Sales"]].notna().all().all()
actual=df.Sales.to_numpy()
pred=df.Predicted_Sales.to_numpy()
err=actual-pred
mae=np.abs(err).mean()
rmse=np.sqrt(np.mean(err**2))
r2=1-np.sum(err**2)/np.sum((actual-actual.mean())**2)
print(f"Rows: {len(df):,} | MAE: {mae:.2f} | RMSE: {rmse:.2f} | R²: {r2:.4f}")
daily=df.groupby("Date")[["Sales","Predicted_Sales"]].sum()
fig,ax=plt.subplots(figsize=(12,4.6),facecolor="#f3f6f9")
ax.plot(daily.index,daily.Sales/1e3,color="#14334b",label="Actual",lw=1.45)
ax.plot(daily.index,daily.Predicted_Sales/1e3,color="#15929a",label="Predicted",lw=1.3,alpha=.8)
ax.set_title("Held-out daily sales: actual vs predicted",loc="left",fontsize=17,weight="bold")
ax.set_ylabel("Sales (thousand units)");ax.legend(frameon=False,ncol=2)
ax.grid(axis="y",alpha=.2);ax.spines[["top","right","left"]].set_visible(False)
fig.text(.09,.02,f"{len(df):,} held-out rows | MAE {mae:.2f} | RMSE {rmse:.2f} | R² {r2:.4f}",color="#536a7d")
fig.tight_layout(rect=[0,.06,1,1]);fig.savefig("prediction_evidence.png",dpi=140,bbox_inches="tight",facecolor=fig.get_facecolor())
