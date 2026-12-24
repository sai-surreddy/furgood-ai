import pandas as pd

df = pd.read_csv(r"D:\kaggle\data\raw\petfinder-adoption-prediction\train\train.csv")
desc = df["Description"].fillna("")
kws = [
    "vet", "medical", "surgery", "bill", "steril", "spay", "neuter",
    "vaccin", "urgent", "abandoned", "injured", "stray", "rescued",
    "fund", "food", "kibble", "rm", "ringgit", "foster", "blind",
    "parvo", "tick", "mange", "whatsapp", "call", "sms",
]
print("Keyword prevalence in 14,993 descriptions and long_stay rate:")
ls = df["AdoptionSpeed"] == 4
for k in kws:
    m = desc.str.contains(rf"\b{k}", case=False, regex=True)
    if m.sum() >= 15:
        print(
            f"  {k:12s}: count={m.sum():4d} ({m.mean()*100:4.1f}%)  "
            f"long_stay={ls[m].mean()*100:4.1f}%  mean_fee={df.loc[m, 'Fee'].mean():.1f}"
        )

print("\nSample 5 descriptions:")
for _, r in df.dropna(subset=["Description"]).sample(5, random_state=42).iterrows():
    print(f"--- PetID={r.PetID} Type={r.Type} Age={r.Age}m Fee={r.Fee} Speed={r.AdoptionSpeed} ---")
    print(r.Description[:300].replace("\n", " "))
