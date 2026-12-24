import pandas as pd
import numpy as np

base = r"D:\kaggle\data\raw"
adopt = pd.read_csv(f"{base}\\petfinder-adoption-prediction\\train\\train.csv")
adopt_test = pd.read_csv(f"{base}\\petfinder-adoption-prediction\\test\\test.csv")
paw = pd.read_csv(f"{base}\\petfinder-pawpularity-score\\train.csv")
breeds = pd.read_csv(f"{base}\\petfinder-adoption-prediction\\BreedLabels.csv")
colors = pd.read_csv(f"{base}\\ColorLabels.csv")
states = pd.read_csv(f"{base}\\petfinder-adoption-prediction\\StateLabels.csv")

print("=== ADOPTION TRAIN ===", adopt.shape)
print("Columns:", list(adopt.columns))
print("Nulls:\n", adopt.isnull().sum()[adopt.isnull().sum() > 0])
print("\nType (1=Dog, 2=Cat):\n", adopt["Type"].value_counts())
print("\nAdoptionSpeed dist (0=same day,1=1-7d,2=8-30d,3=31-90d,4=no adoption >100d):")
print(adopt["AdoptionSpeed"].value_counts().sort_index())
print("\nAdoptionSpeed %:")
print((adopt["AdoptionSpeed"].value_counts(normalize=True).sort_index() * 100).round(2))

print(
    "\nUnique RescuerIDs train:",
    adopt["RescuerID"].nunique(),
    "test:",
    adopt_test["RescuerID"].nunique(),
    "overlap:",
    len(set(adopt["RescuerID"]) & set(adopt_test["RescuerID"])),
)
res_counts = adopt["RescuerID"].value_counts()
print("Rescuer pet counts quantiles:", res_counts.quantile([0.5, 0.75, 0.9, 0.95, 0.99, 1.0]).to_dict())
print(
    "Rescuers with 1 pet:",
    (res_counts == 1).sum(),
    "of",
    len(res_counts),
    f"({(res_counts==1).mean()*100:.1f}%)",
)
print(
    "Rescuers with <=5 pets:",
    (res_counts <= 5).sum(),
    "of",
    len(res_counts),
    f"({(res_counts<=5).mean()*100:.1f}%), accounting for",
    res_counts[res_counts <= 5].sum(),
    f"pets ({res_counts[res_counts<=5].sum()/len(adopt)*100:.1f}%)",
)
print(
    "Pets from top 5% rescuers:",
    res_counts[res_counts >= res_counts.quantile(0.95)].sum(),
    "of",
    len(adopt),
    f"({res_counts[res_counts >= res_counts.quantile(0.95)].sum()/len(adopt)*100:.1f}%)",
)

print("\n=== KEY DRIVERS VS ADOPTIONSPEED==4 (LONG STAY >100d) ===")
adopt["long_stay"] = (adopt["AdoptionSpeed"] == 4).astype(int)
print("Overall long_stay rate:", round(adopt["long_stay"].mean() * 100, 2), "%")
print("By Type:\n", adopt.groupby("Type")["long_stay"].agg(["count", "mean"]).round(3))
print("By PhotoAmt buckets:\n", adopt.groupby(pd.cut(adopt["PhotoAmt"], [-1, 0, 1, 3, 5, 100]), observed=False)["long_stay"].agg(["count", "mean"]).round(3))
print("By Sterilized (1=Yes,2=No,3=NotSure):\n", adopt.groupby("Sterilized")["long_stay"].agg(["count", "mean"]).round(3))
print("By Vaccinated (1=Yes,2=No,3=NotSure):\n", adopt.groupby("Vaccinated")["long_stay"].agg(["count", "mean"]).round(3))
print("By Health (1=Healthy,2=MinorInjury,3=SeriousInjury):\n", adopt.groupby("Health")["long_stay"].agg(["count", "mean"]).round(3))
print("By Age (months) buckets:\n", adopt.groupby(pd.cut(adopt["Age"], [-1, 3, 12, 36, 72, 999]), observed=False)["long_stay"].agg(["count", "mean"]).round(3))
print("By Fee==0 vs >0:\n", adopt.groupby(adopt["Fee"] == 0)["long_stay"].agg(["count", "mean"]).round(3))
adopt["desc_len"] = adopt["Description"].fillna("").str.len()
print("By Description len buckets:\n", adopt.groupby(pd.cut(adopt["desc_len"], [-1, 0, 50, 150, 400, 99999]), observed=False)["long_stay"].agg(["count", "mean"]).round(3))
print("By Breed1 Mixed (307=Mixed Breed, 266=Domestic Short Hair, 265=Domestic Medium Hair, 264=Domestic Long Hair, 299=Tabby):\n", adopt.groupby(adopt["Breed1"].isin([307, 266, 265, 264, 299]))["long_stay"].agg(["count", "mean"]).round(3))
print("By State top 8:\n", adopt.merge(states, left_on="State", right_on="StateID").groupby("StateName")["long_stay"].agg(["count", "mean"]).sort_values("count", ascending=False).head(8).round(3))
print("By Quantity > 1 (litters/bonded pairs):\n", adopt.groupby(adopt["Quantity"] > 1)["long_stay"].agg(["count", "mean"]).round(3))

print("\n=== PAWPULARITY TRAIN ===", paw.shape)
print("Columns:", list(paw.columns))
print(paw["Pawpularity"].describe().round(2))
feat_cols = [c for c in paw.columns if c not in ["Id", "Pawpularity"]]
print("Mean & correlation with Pawpularity:")
for c in feat_cols:
    m1 = paw.loc[paw[c] == 1, "Pawpularity"].mean()
    m0 = paw.loc[paw[c] == 0, "Pawpularity"].mean()
    corr = paw[c].corr(paw["Pawpularity"])
    print(f"  {c:16s} rate={paw[c].mean():.3f}  corr={corr:+.4f}  mean_1={m1:.2f}  mean_0={m0:.2f}")
