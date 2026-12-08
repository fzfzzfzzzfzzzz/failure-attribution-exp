"""Separate the Brier effect of averaging from improvement over the original order."""
import json

import numpy as np
from scipy.special import softmax

from kev4b_probability_design import OUT, frozen, read, rowkey
from kev4b_probability_pairs import resample, ci
from kev4b_signal_analysis import gold_table


def main():
    assert (OUT/"model/evaluation.json").is_file()
    labels=gold_table(OUT/"labels.jsonl")
    rows=read(OUT/"new_bundles.jsonl")
    result={}
    for ds in sorted({r["dataset"] for r in rows}):
        result[ds]={}
        for panel in ("main","external"):
            qs=[r for r in rows if r["dataset"]==ds and (r["split"]=="external")== (panel=="external")]
            if not qs:
                continue
            ix=resample(qs)
            result[ds][panel]={}
            for family in ("orthogonal","permutations"):
                individual,ensemble,original,variation=[],[],[],[]
                for r in qs:
                    pool=r["pool"]; y=np.eye(5)[pool.index(labels[rowkey(r)])]
                    ps=np.array([softmax([dict(zip(v["order"],v["logits"]))[c] for c in pool]) for v in r[family][:10]])
                    mean=ps.mean(axis=0)
                    individual.append(np.square(ps-y).sum(axis=1).mean())
                    ensemble.append(np.square(mean-y).sum())
                    original.append(np.square(ps[0]-y).sum())
                    variation.append(np.square(ps-mean).sum(axis=1).mean())
                assert np.allclose(np.subtract(individual,ensemble),variation,rtol=1e-10,atol=1e-12)
                result[ds][panel][family]=dict(n=len(qs),single_original=float(np.mean(original)),mean_individual_brier=float(np.mean(individual)),
                        mean_distribution_brier=float(np.mean(ensemble)),mean_squared_dispersion=float(np.mean(variation)),
                        ensemble_minus_original=ci(np.subtract(ensemble,original),ix))
    frozen(OUT/"brier_decomposition.json",(json.dumps(result,indent=2)+"\n").encode())


if __name__=="__main__":
    main()
