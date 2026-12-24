"""Link the exact local encoder into the downloaded private selectors, without copying weights."""
import json
import os
from pathlib import Path
from stage_training import FAST
from validate_training import HERE,check


def main():
    from dama_model.fast import FastSelector
    common=FAST/"out_colab_stage1a/colbert_ft"
    config=FAST/"out_colab_stage1b/B/cache/fastnet_ft_distill/colbert/colbert.json"
    for name in ("control","support"):
        folder=HERE/"out_train/cache"/f"fastnet_{name}"
        check(folder,name)
        target=folder/"colbert"
        target.mkdir(exist_ok=True)
        for src in (config,common/"bert",common/"linear.pt"):
            dest=target/src.name
            if not dest.is_symlink():
                dest.symlink_to(os.path.relpath(src,target))
            assert dest.resolve(strict=True)==src.resolve(strict=True)
        loaded=FastSelector.load(folder,device="cpu",strict_colbert=True)
        print(name,loaded.fingerprint())
        del loaded


if __name__=="__main__":
    main()
