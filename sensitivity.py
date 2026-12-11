#python script for TRB sensitivity analysis
#
# Lines marked  # >>> CHANGED  differ from the original script.
# Lines marked  # >>> NEW      were added.
# Unmarked lines are unchanged from the original.

import numpy as np
import pandas as pd

#panda stuff to get data from csv
df = pd.read_csv('distances_and_SVI_CSV.csv', dtype={"GEOIDFQ": str})  # >>> CHANGED: read GEOIDFQ as text so the ID is not rounded
#labeling each relevant column from the csv bc names in csv are a bit confusing rn
df["hosp_dist"]=df["distance_norm"]
df["pharm_dist"]=df["distance_norm_2"]
df["svi"]=df["RPL_THEMES- SVI"]                                    # >>> CHANGED: header has a space after the hyphen; old name crashed
df["centroid"]=df["GEOIDFQ"].str.replace("1500000US", "", regex=False)  # >>> CHANGED: centroid_GEOID was rounded to 3.1142E+11 (only 94 unique values); GEOIDFQ is intact

X = df[["hosp_dist", "pharm_dist", "svi"]].to_numpy()               # >>> NEW: one row per block group, columns = [hospital, pharmacy, SVI]

#base scenario weights and cutoff for desert classification
base_weights=(1/3, 1/3, 1/3)
base_cutoff=0.5
df["pdi_base"]=df["hosp_dist"]*base_weights[0]+df["pharm_dist"]*base_weights[1]+df["svi"]*base_weights[2]
base_flag = (df["pdi_base"] >= base_cutoff).to_numpy()              # >>> CHANGED: replaces the iterrows() loop (same result, vectorized)
desert_list = df.loc[base_flag, "centroid"].tolist()                # >>> CHANGED: replaces the iterrows() loop
print("Base scenario desert list:", desert_list)
print("Base scenario number of deserts:", len(desert_list))         # >>> NEW

#iteration part by increments
weight_step=0.1
cutoff_values=np.round(np.arange(0.3, 0.751, 0.05), 2)              # >>> CHANGED: rounded so cutoffs are exactly 0.30, 0.35, ... 0.75

results=[]
desert_count = np.zeros(len(df))                                    # >>> NEW: how many scenarios flag each block group

#hospital incrementation
for h in range(11):                                                 # >>> CHANGED: integer steps (0..10) instead of np.arange on decimals,
    for p in range(11 - h):                                         # >>> CHANGED:   which produced 4 weight sets with SVI weight = -0.1
        hosp_weight  = h * weight_step                              # >>> CHANGED
        pharm_weight = p * weight_step                              # >>> CHANGED
        svi_weight   = round(1.0 - hosp_weight - pharm_weight, 10)  # >>> CHANGED: always >= 0 and weights sum to 1
        pdi = X @ np.array([hosp_weight, pharm_weight, svi_weight]) # >>> CHANGED: computed once per weight set, not once per cutoff
        for cutoff in cutoff_values:
            flag = pdi >= cutoff                                    # >>> CHANGED: replaces the iterrows() loop
            desert_list = df.loc[flag, "centroid"].tolist()         # >>> CHANGED: replaces the iterrows() loop
            desert_count += flag                                    # >>> NEW
            overlap = (flag & base_flag).sum()                      # >>> NEW: Jaccard overlap with base-case desert set
            union   = (flag | base_flag).sum()                      # >>> NEW
            results.append(
                {
                    "hosp_weight": hosp_weight,
                    "pharm_weight": pharm_weight,
                    "svi_weight": svi_weight,
                    "cutoff": cutoff,
                    "n_deserts": len(desert_list),                  # >>> NEW
                    "jaccard_vs_base": overlap / union if union else 1.0,  # >>> NEW
                    "desert_list": ";".join(desert_list)            # >>> CHANGED: saved as text "id1;id2;..." instead of a Python list
                }
            )

results_df=pd.DataFrame(results)
results_df.to_csv("sensitivity_analysis_results.csv", index=False)

# >>> NEW: per-block-group robustness = share of all scenarios in which it is a desert
n_scenarios = len(results)                                          # >>> NEW
df["desert_freq"] = desert_count / n_scenarios                      # >>> NEW
df["base_desert"] = base_flag                                       # >>> NEW
df.sort_values("desert_freq", ascending=False)[                     # >>> NEW
    ["centroid", "COUNTYFP", "POPULATION", "distance_miles", "distance_miles_2",
     "svi", "pdi_base", "base_desert", "desert_freq"]
].to_csv("sensitivity_by_blockgroup.csv", index=False)              # >>> NEW

print(f"{n_scenarios} scenarios run")                               # >>> NEW
print("Desert count range:", results_df.n_deserts.min(), "to", results_df.n_deserts.max())  # >>> NEW
print("Block groups that are deserts in >=60% of scenarios:", int((df.desert_freq >= 0.6).sum()))  # >>> NEW
