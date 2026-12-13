"""RELAY E0: extract raw-unit blood markers (instances 0/1), medication flags, primary cause of death and leucocyte telomere length.
UKB source files are opened read-only; outputs only under work/ukb_core/pheno."""
import os  # Release path configuration; no scientific specification changed.
import os, time, warnings
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.csv as pc, pyarrow.parquet as pq
warnings.filterwarnings("ignore")
W = (os.environ.get('RELAY_UKB_PIPELINE_ROOT', 'data/ukb_pipeline') + ''); WO = (os.environ.get('RELAY_WORK_ROOT', 'work') + ''); V = WO + "/ukb_core"; P = V + "/pheno/"
os.makedirs(P, exist_ok=True)
F1 = (os.environ.get('RELAY_UKB_SOURCE_ROOT', 'data/ukb') + '/biomarkers.csv')
FG = (os.environ.get('RELAY_UKB_SOURCE_ROOT', 'data/ukb') + '/genetic_fields.csv')
T0 = time.time()
def tm(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
def header(p):
    with open(p, "r", errors="replace") as f: return [c.strip().strip('"') for c in f.readline().rstrip("\r\n").split(",")]
def cols(h, fields, inst=None):
    r = []
    for f in fields:
        p = f"{f}-"
        r += [c for c in h if c.startswith(p) and (inst is None or int(c[len(p):].split(".")[0]) in inst)]
    return r
def read(p, names, strcols):
    ro = pc.ReadOptions(block_size=1 << 27, use_threads=True)
    ty = {c: (pa.string() if c in strcols else pa.float64()) for c in names}; ty["eid"] = pa.int64()
    co = pc.ConvertOptions(include_columns=names, column_types=ty, strings_can_be_null=True, quoted_strings_can_be_null=True)
    return pc.read_csv(p, read_options=ro, convert_options=co).to_pandas()
BLOOD = {30780: "ldl", 30690: "tc", 30760: "hdl", 30870: "tg", 30740: "glu", 30750: "hba1c", 30710: "crp", 30730: "ggt",
         30620: "alt", 30140: "neut", 30120: "lymph", 30640: "apob", 30630: "apoa"}
h1 = header(F1)
sel = ["eid"] + cols(h1, list(BLOOD), [0, 1]) + cols(h1, [6177, 6153], [0, 1]) + cols(h1, [2443], [0]) + cols(h1, [40001], [0])
sel = list(dict.fromkeys(sel)); strc = set(c for c in sel if c.startswith("40001-"))
tm("F1 columns", len(sel))
d = read(F1, sel, strc); tm("read F1", d.shape)
X = pd.DataFrame({"eid": d.eid.values})
for f, nm in BLOOD.items():
    for i in (0, 1):
        c = f"{f}-{i}.0"; X[f"{nm}{i}"] = d[c].values if c in d.columns else np.nan
for i in (0, 1):
    mc = [c for c in d.columns if c.startswith((f"6177-{i}.", f"6153-{i}."))]
    X[f"cholmed{i}"] = d[mc].isin([1]).any(axis=1).astype(float).values
    X[f"bpmed{i}"] = d[mc].isin([2]).any(axis=1).astype(float).values
    X[f"insulin{i}"] = d[mc].isin([3]).any(axis=1).astype(float).values
X["diabdx0"] = d["2443-0.0"].values if "2443-0.0" in d.columns else np.nan
X["cod"] = d["40001-0.0"].values if "40001-0.0" in d.columns else None
del d
hg = header(FG)
tc_ = [c for c in ["22191-0.0", "22192-0.0"] if c in hg]
if tc_:
    G = read(FG, ["eid"] + tc_, set()); G.columns = ["eid"] + ["ltl_adj" if c.startswith("22191") else "ltl_z" for c in tc_]
    X = X.merge(G, on="eid", how="left"); tm("telomere merged", G.shape)
pq.write_table(pa.Table.from_pandas(X, preserve_index=False), P + "extra.parquet"); tm("extra written", X.shape)
# ---- LDL phenotype for the cis (HMGCR/PCSK9) positive-control GWAS in the GWAS halves A1+A2
D = pd.read_parquet(W + "/pheno/cohort.parquet", columns=["eid", "fid", "iid", "grp"]).merge(X[["eid", "ldl0", "cholmed0"]], on="eid", how="left")
m = D.grp.isin(["A1", "A2"]).values & D.ldl0.notna().values
ldl = np.where(D.cholmed0.values == 1, D.ldl0.values / 0.7, D.ldl0.values)
z = np.full(len(D), np.nan); z[m] = (ldl[m] - ldl[m].mean()) / ldl[m].std()
t = D.loc[m, ["fid", "iid"]].rename(columns={"fid": "#FID", "iid": "IID"}); t["ldl"] = np.clip(z[m], -5, 5)
t.to_csv(P + "pheno_ldl.tsv", sep="\t", index=False, float_format="%.6g")
D.loc[D.grp.isin(["A1", "A2"]).values, ["fid", "iid"]].rename(columns={"fid": "#FID", "iid": "IID"}).to_csv(P + "keep_A12.txt", sep="\t", index=False)
summ = {"n_extra": len(X), "ldl_A12": int(m.sum()), "ldl_mean_mmol": float(ldl[m].mean()), "ldl_sd_mmol": float(ldl[m].std()),
        "cholmed0_A12": float(np.nanmean(D.cholmed0.values[m])), "ltl_nonmiss": int(X["ltl_z"].notna().sum()) if "ltl_z" in X else 0}
pd.Series(summ).to_csv(V + "/out/e0_extract_summary.csv", header=False); print(summ); tm("extract done")
