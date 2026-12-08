"""Write a separate Stage08 manifest after verification; never touch the final run."""
from __future__ import annotations

from .common import ROOT, OUT, json_write, sha, verify_sources


def main() -> None:
    verify_sources()
    docs=ROOT/"assignments/bt3/docs"
    outputs={p.relative_to(OUT).as_posix():{"sha256":sha(p),"bytes":p.stat().st_size}
             for p in sorted(OUT.rglob("*")) if p.is_file() and p.name!="STUDY_MANIFEST.json"}
    code={p.relative_to(ROOT).as_posix():sha(p) for p in sorted((ROOT/"assignments/bt3/stage08").glob("*.py"))}
    code["assignments/bt3/stage08/protocol.yaml"]=sha(ROOT/"assignments/bt3/stage08/protocol.yaml")
    documents={p.relative_to(ROOT).as_posix():sha(p) for p in
               (docs/"STAGE08_EXPLANATORY_STUDY_REPORT.md",docs/"BT3_EXPLANATORY_STORIES.md",
                docs/"STAGE08_FIGURE_INDEX.md",docs/"RESEARCH_FINDINGS.md",ROOT/"assignments/bt3/README.md")}
    assets={p.relative_to(ROOT).as_posix():sha(p) for p in sorted((docs/"assets").glob("stage08_*.png"))}
    manifest={"study":"exploratory_post_selection/post_test_research","source_run":"results/bt3/stage05_06/final_20261208",
              "source_hash_inventory_sha256":sha(OUT/"SOURCE_SHA256.json"),
              "original_lock_sha256":sha(ROOT/"results/bt3/stage05_06/final_20261208/cv/MODEL_SELECTION_LOCK.json"),
              "original_bundle_sha256":sha(ROOT/"results/bt3/stage05_06/final_20261208/retrain/final_bundle.joblib"),
              "original_final_manifest_sha256":sha(ROOT/"results/bt3/stage05_06/final_20261208/FINAL_RUN_MANIFEST.json"),
              "outputs":outputs,"code_sha256":code,"document_sha256":documents,"selected_asset_sha256":assets}
    json_write(OUT/"STUDY_MANIFEST.json",manifest)
    print("manifest complete",len(outputs),len(code),len(documents),len(assets))


if __name__=="__main__":main()
