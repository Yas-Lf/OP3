"""Resume selected E5 seeds with stale categorical caches cleared before masking."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from op3 import source

import sb3_contrib.common.maskable.distributions as distributions
import long_e5 as study


class FreshCategorical(distributions.MaskableCategorical):
    def apply_masking(self, masks):
        # SB3 reinitializes Categorical with new logits. Avoid validating the
        # previous softmax cache against the new distribution during __init__.
        self.__dict__.pop("probs", None)
        super().apply_masking(masks)


def resume(seed):
    distributions.MaskableCategorical = FreshCategorical
    local = study.ROOT/"models/v2/long_e5/0.93"
    cfg = json.loads((local/"config.json").read_text())
    if not (local/f"E5-{seed}/latest.pkl").exists():
        raise FileNotFoundError("Missing recovery snapshot")
    for name,digest in cfg["sources"].items():
        if hashlib.sha256(source(name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    if study.manifest()["dataset"]!=cfg["dataset"]:
        raise ValueError("Dataset changed")
    study.train((local,seed,.93,True))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds",type=int,nargs="+",choices=study.SEEDS)
    seeds = sorted(set(parser.parse_args().seeds))
    with ProcessPoolExecutor(len(seeds)) as pool:
        list(pool.map(resume,seeds))
