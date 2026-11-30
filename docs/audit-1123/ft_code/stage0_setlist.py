import pandas as pd, json
R = pd.read_csv("stage0/pipeline_sets_split.csv"); done = {json.loads(l)["set"] for l in open("stage0/offset_pipeline_sets.jsonl")}
print(" ".join(R[R.split.isin(["dev", "test"]) & ~R.set.isin(done)].set))
