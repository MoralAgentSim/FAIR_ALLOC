"""app_Q3_collect_prompts.py — 收集新 harness prompts（附录 Q.3 / tex TODO#2）。

Source: configs/configT_mini_moral_*/prompts/
（morality/*.txt 各 profile prompt；rules.txt / strategies.txt 环境规则）。
输出：prompt 原文复制到 appendix/data/prompts/，清单 CSV 到 appendix/tables/。
"""
import hashlib
import shutil
import app_common as A
import pandas as pd

CFG = A.REPO_ROOT / "configs"
prompt_root = A.DATA_DIR / "prompts"
prompt_root.mkdir(parents=True, exist_ok=True)

rows = []
for cfg_dir in sorted(CFG.glob("configT_mini_moral_*")):
    prompts_dir = cfg_dir / "prompts"
    if not prompts_dir.exists():
        continue
    files = sorted(list(prompts_dir.glob("*.txt"))) + sorted(list(prompts_dir.glob("morality/*.txt")))
    for p in files:
        rel = p.relative_to(prompts_dir)
        digest = hashlib.sha256(p.read_bytes()).hexdigest()[:8]
        dst = prompt_root / f"{cfg_dir.name}__{rel.name}"
        shutil.copy2(p, dst)
        rows.append({
            "prompt_id": f"{cfg_dir.name}__{rel.name}",
            "config_dir": cfg_dir.name,
            "file": str(rel),
            "bytes": p.stat().st_size,
            "sha256_8": digest,
        })
out = pd.DataFrame(rows).sort_values("prompt_id").reset_index(drop=True)
A.save_csv(out, "app_Q3_prompt_inventory.csv", sub="tables")
print(f"collected {len(out)} prompt files → appendix/data/prompts/")
