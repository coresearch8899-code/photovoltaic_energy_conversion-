"""R6: version-neutral case manifest tables/ecgb_case_manifest.csv (same content as r2_case_manifest.csv written by
p09_r2.py, whose name reflects the design generation, not the manuscript version). Checks 229 unique cases,
205 open / 24 restricted, and that no measurement column is included (identifiers and counts only)."""
import os
import pandas as pd

TAB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tables")
m = pd.read_csv(os.path.join(TAB, "r2_case_manifest.csv"))
assert len(m) == 229 and m.case.is_unique, (len(m), m.case.is_unique)
assert (m.access == "open").sum() == 205 and (m.access == "restricted").sum() == 24
assert set(m.columns) <= {"set", "case", "level", "src", "tgt", "src_site", "tgt_site", "direction", "access", "flagged", "n_days"}
# stable key: the integer 'case' is a run-local index (restricted cases interleave in the full run), the key is not
m.insert(1, "case_key", m.level + ":" + m.src.astype(str) + ">" + m.tgt.astype(str))
assert m.case_key.is_unique
m.to_csv(os.path.join(TAB, "ecgb_case_manifest.csv"), index=False)
print("ecgb_case_manifest.csv:", len(m), "cases;", m.groupby(["level", "access"]).size().to_dict())
