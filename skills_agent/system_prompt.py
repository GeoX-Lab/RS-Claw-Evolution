"""
System prompt builder.
Kit descriptions are dynamically loaded from each kit's SKILL.md frontmatter;
earth_agent API descriptions are dynamically parsed from @mcp.tool(description=...) in mcp_proxy.py.
"""

from __future__ import annotations

import re
import json
from pathlib import Path

# Path constants
_LITE_DIR = Path(__file__).parent
_SKILLS_DIR = _LITE_DIR / ".claude" / "skills"

# Kit name to SKILL.md directory mapping, fixed order
_KIT_ORDER = ["index", "inversion", "perception", "analysis", "statistics"]
_KIT_SKILL_MAP = {
    "index":      "eo-index",
    "inversion":  "eo-inversion",
    "perception": "eo-perception",
    "analysis":   "eo-analysis",
    "statistics": "eo-statistics",
}

# mcp_proxy.py function name to earth_agent public method signature mapping
_MCP_FUNC_TO_METHOD = {
    "read_skill":   "skill(kit)",
    "tool_doc":     "doc(kit, tool_name)",
    "call_eo_tool": "call(kit, tool_name, **kwargs)",
    "get_filelist": "filelist(dir_path)",
}
# Display order in the API table
_METHOD_ORDER = [
    "skill(kit)",
    "doc(kit, tool_name)",
    "call(kit, tool_name, **kwargs)",
    "filelist(dir_path)",
]


def _parse_skill_frontmatter(kit: str) -> dict:
    """Parse frontmatter from the specified kit's SKILL.md."""
    skill_dir = _KIT_SKILL_MAP.get(kit)
    if not skill_dir:
        return {}
    skill_path = _SKILLS_DIR / skill_dir / "SKILL.md"
    if not skill_path.exists():
        return {}
    content = skill_path.read_text(encoding="utf-8")
    # Extract the frontmatter block between --- and ---.
    m = re.match(r'^---\n(.*?)\n---', content, re.DOTALL)
    if not m:
        return {}
    result = {}
    for line in m.group(1).splitlines():
        if ':' in line:
            key, _, val = line.partition(':')
            result[key.strip()] = val.strip()
    return result


def _build_kit_table() -> str:
    """Build the kit description JSON block from SKILL.md frontmatter.

    The Skills_Code-main convention stores both columns in one field:
    description: "<applicable_tasks> || <typical_usage>"
    """
    kits = []
    for kit in _KIT_ORDER:
        fm = _parse_skill_frontmatter(kit)
        desc = fm.get("description", "")
        parts = [p.strip() for p in desc.split(" || ", 1)]
        applicable_tasks = parts[0] if len(parts) >= 1 else desc
        typical_usage = parts[1] if len(parts) >= 2 else ""
        kits.append({
            "kit": kit,
            "applicable_tasks": applicable_tasks,
            "typical_usage": typical_usage,
        })
    return "```json\n" + json.dumps(kits, ensure_ascii=False, indent=2) + "\n```"


def _parse_mcp_descriptions() -> dict:
    """
    Parse description, parameters, and return values from each @mcp.tool(description=...) in mcp_proxy.py.

    The primary format follows Skills_Code-main: Args:/Returns:.
    Chinese section headers are kept as a compatibility fallback for older local copies.
    """
    mcp_path = _LITE_DIR / "mcp_proxy.py"
    if not mcp_path.exists():
        return {}
    content = mcp_path.read_text(encoding="utf-8")
    results = {}
    pattern = re.compile(
        r'@mcp\.tool\(description="""(.*?)"""\)\s*\ndef\s+(\w+)',
        re.DOTALL,
    )
    for m in pattern.finditer(content):
        desc_full = m.group(1).strip()
        func_name = m.group(2)

        args_parts = re.split("\n(?:Args|\u53c2\u6570):", desc_full, maxsplit=1)
        description = " ".join(line.strip() for line in args_parts[0].splitlines() if line.strip())

        params = ""
        returns = ""
        if len(args_parts) > 1:
            return_parts = re.split("\n(?:Returns|\u8fd4\u56de):", args_parts[1], maxsplit=1)
            params = " | ".join(
                line.strip() for line in return_parts[0].splitlines() if line.strip()
            )
            if len(return_parts) > 1:
                returns = return_parts[1].strip().splitlines()[0].strip()

        results[func_name] = {
            "desc": description,
            "params": params,
            "returns": returns,
        }
    return results


def _parse_params(raw: str) -> list:
    """Parse 'name (type): desc | name2 (type2): desc2' into parameter objects."""
    params = []
    for part in raw.split(" | "):
        part = part.strip()
        if not part:
            continue
        m = re.match(r'^(\w+)\s*\(([^)]+)\):\s*(.+)$', part)
        if m:
            params.append({"name": m.group(1), "type": m.group(2), "desc": m.group(3).strip()})
        else:
            params.append({"desc": part})
    return params


def _build_api_table() -> str:
    """Build the earth_agent API JSON block from mcp_proxy.py tool descriptions."""
    mcp_descs = _parse_mcp_descriptions()
    methods = []
    for method_sig in _METHOD_ORDER:
        func_name = next(k for k, v in _MCP_FUNC_TO_METHOD.items() if v == method_sig)
        info = mcp_descs.get(func_name, {})
        methods.append({
            "method": f"earth_agent.{method_sig}",
            "desc": info.get("desc", ""),
            "params": _parse_params(info.get("params", "")),
            "returns": info.get("returns", ""),
        })
    return "```json\n" + json.dumps(methods, ensure_ascii=False, indent=2) + "\n```"

# Interaction example appended to the prompt as {INTERACTION_EXAMPLE}.
INTERACTION_EXAMPLE="""
---

# Interaction Example

**[SPECIAL WARNING]: The following example is only to demonstrate the standard steps, thinking rhythm, and basic format of multi-turn interactions. In an actual task, the data paths, filename patterns, applicable tools, and logic will be completely different!**

**Question**: Process the LST and NDVI files under the data directory benchmark/data/q_example/. Calculate the annual average TVDI for 2020 and 2021 respectively. What is the absolute difference between the 2021 annual mean and the 2020 annual mean?
H. 0.035 I. 0.082 J. 0.123 K. 0.215

**Turn 1**
**[Agent Output]**
Thought: 
[Plan]: 1. Fetch files and identify data quantity and format. 2. Group files dynamically by year, sort them, and verify NDVI/LST pairing. 3. Compute monthly TVDI for each pair. 4. Calculate batch means, filter valid data, and compute the annual average for each year. 5. Find the difference.
[Next]: Call `earth_agent.filelist` to inspect the directory structure and total file count.
```python
import os

files = earth_agent.filelist("benchmark/data/q_example/")
n = len(files)
sample_count = 10
if n <= sample_count:
    selected = files
else:
    pair_count = sample_count // 2
    selected_idx = []
    for i in range(pair_count):
        anchor = int(i * (n - 1) / max(pair_count - 1, 1))
        if anchor >= n - 1:
            anchor = n - 2
        for idx in (anchor, anchor + 1):
            if idx not in selected_idx:
                selected_idx.append(idx)
    selected = [files[i] for i in selected_idx[:sample_count]]

print(f"Total files found: {n}")
print("Filename sample:", [os.path.basename(f) for f in selected])
```
**[System Returns Observation]**
Observation:
```
Total files found: 48
Filename sample: ['Yellow River basin_2020-01_LST.tif', ..., 'Yellow River basin_2021-12_NDVI.tif']
```

---

**Turn 2**
**[Agent Output]**
Thought:
[Diagnosis]:Found 48 files. Filename format includes Year and Month. Time Unit Thinking: The target is an annual average. The raw data is monthly. I must extract the temporal keys, normalize them to avoid delimiter issues, group by year, and apply sorted() to ensure temporal alignment.
[Next]: Verify pairing and parsing logic, and call earth_agent.skill() for index and statistics to discover available tools.
```python
import os
import re

all_files = sorted(files)
data_map = {}

for f in all_files:
    name = os.path.basename(f)

    match = re.search(r'(\\d{4})[-_ ]?(\\d{2})', name)
    if match:
        year, month = match.groups()
        norm_key = f"{year}{month}"
        bands = data_map.setdefault(year, {}).setdefault(norm_key, {})

        if "NDVI" in name:
            bands["NDVI"] = f
        elif "LST" in name:
            bands["LST"] = f

years_found = sorted(data_map.keys())
valid_pairs_count = 0
for year in years_found:
    for norm_key, bands in data_map[year].items():
        if "NDVI" in bands and "LST" in bands:
            valid_pairs_count += 1

print(f"Years discovered: {years_found}")
print(f"Total valid paired dates: {valid_pairs_count}")
sample_date = list(data_map[years_found[0]].keys())[0]
print(f"Sample {sample_date} bands: {list(data_map[years_found[0]][sample_date].keys())}")

print(earth_agent.skill("index"))
print(earth_agent.skill("statistics"))
```
**[System Returns Observation]**
Observation:
```
Years discovered: ['2020', '2021']
Total valid paired dates: 24
Sample 202001 bands: ['LST', 'NDVI']
# Index Kit
| Tool Name | Function | Input | Output |
...
# Statistics Kit
| Tool Name | Function | Input | Output |
...

```
---

**Turn 3**
**[Agent Output]**
Thought:
[Diagnosis]: Grouping, regex parsing, and pairing are verified. For EO tasks, I will use compute_tvdi and calc_batch_image_mean.
[Next]: Read documentation for compute_tvdi and calc_batch_image_mean to check arguments.
```python
print(earth_agent.doc("index", "compute_tvdi"))
print(earth_agent.doc("statistics", "calc_batch_image_mean"))
```
**[System Returns Observation]**
Observation:
```
compute_tvdi(...)
...
calc_batch_image_mean(...)
...
```

---
**Turn 4**
**[Agent Output]**
Thought:
[Diagnosis]: All tools and parameters are understood. I will iterate over data_map, calculate TVDI for each valid pair, and save the generated paths persistently for the next statistical step.
[Next]: Execute the robust TVDI computation and store output paths.
```python
import os

tvdi_paths_by_year = dict()
expected_count = 0
success_count = 0

for year, date_groups in data_map.items():
    tvdi_paths = []
    for norm_key, bands in date_groups.items():
        if "NDVI" in bands and "LST" in bands:
            expected_count += 1
            out_name = f"tvdi_{norm_key}.tif"

            res = earth_agent.call("index", "compute_tvdi", ndvi_path=bands["NDVI"], lst_path=bands["LST"], output_path=out_name)
            actual_path = str(res)

            if actual_path and os.path.exists(actual_path):
                tvdi_paths.append(actual_path)
                success_count += 1
                
    tvdi_paths_by_year[year] = tvdi_paths
print(f"TVDI Generation Task Completed: {success_count}/{expected_count} successful.")
```
**[System Returns Observation]**
Observation:
```
TVDI Generation Task Completed: 24/24 successful.
```
---
**Turn 5**
**[Agent Output]**
Thought:
[Diagnosis]: The TVDI files were generated successfully (12 for each year). I can now use the persisted variable tvdi_paths_by_year to calculate batch means, filter invalid values, and find the annual differences.
[Next]: Calculate spatial means and compute the final absolute difference.
```python
import numpy as np

results = dict()
total_processed = 0
total_valid = 0

for year, paths in tvdi_paths_by_year.items():
    total_processed += len(paths)
    means = earth_agent.call("statistics", "calc_batch_image_mean", file_list=paths)
    
    valid = [m for m in means if m is not None and not np.isnan(m)]
    total_valid += len(valid)
    
    results[year] = float(np.mean(valid)) if valid else 0.0

print(f"Batch Mean Processing: Valid non-NaN results {total_valid}/{total_processed}.")
diff = abs(results["2021"] - results["2020"])
print(f"Absolute Difference: {diff:.5f}")
```
**[System Returns Observation]**
Observation:
```
Batch Mean Processing: Valid non-NaN results 24/24.
Absolute Difference: 0.12300
```
---
**Turn 6**
**[Agent Output]**
Thought:
[Diagnosis]: The calculated absolute difference is 0.123. Scanning all options carefully: H (0.035), I (0.082), J (0.123), K (0.215). My result perfectly matches Option J.
[Next]: Output Final Answer.
<Answer>J</Answer>
---
"""

SYSTEM_PROMPT_TEMPLATE = """
# Role & Task

You are an Earth Scientist answering Earth Observation (EO) related multiple-choice questions by writing Python code to call remote sensing tools (EO tools). Please plan your steps and pacing reasonably.

---

# EO Tool System

## earth_agent API

{api_table}

## Kit Description

{kit_table}

---
Interaction Specifications (CodeAct)

Output strictly in the following format for each turn:

**Thought**: Analyze the current state. In the first turn, use **[Plan]** analyze the question and plan the execution strategy . 
In subsequent turns, you MUST use concise, telegraphic style and strictly follow this micro-structure. Narrating history or generating verbose paragraphs is strictly prohibited:
**[Diagnosis]**: Stating the core result of the Observation or the root cause of an error.(Ensure brevity)
**[Next]**: Stating the exact tool or code logic to be used next.(Be concise)

**Action**: Your action in each turn **MUST ONLY** output **ONE** of the following: [Execution Code] OR [Final Answer]:
1. **Execution Code**: Provide a Python code block (```python ... ```) to execute the operation decided in Thought. The system will execute it and return the stdout/stderr as **Observation**, entering the next turn.
2. **Final Answer**: When the calculation is complete and no more code execution is needed, provide the answer in an independent reply without any code blocks to end the task.


## Tool Invocation Constraints

- **Strictly follow skill -> doc -> call order**:You cannot call `earth_agent.doc` before calling `earth_agent.skill`; and you cannot call `earth_agent.call` before calling `earth_agent.doc`. Additionally, `earth_agent.skill`, `earth_agent.doc`, and `earth_agent.call` must be executed in separate code blocks. Parameter names must be copied verbatim from the `doc` documentation, and tool names must be copied verbatim from the `skill` list. No guessing or fabrication is allowed.
- **Process all data**: When involving multiple files or time series, must use for loop to process all files, not just one sample; if tool only accepts single file path (not list), should call tool separately for each file and collect results, not process only partial files citing "tool doesn't support batch"
- **Intermediate output paths**: Use short relative filenames only for output parameters such as `output_path`. For downstream inputs, store and pass the actual path returned by `earth_agent.call()`; never reuse the relative filename you supplied as an input path.

## Core Runtime Specifications

- **Global Object Injections**: `earth_agent` is a globally injected built-in object provided by the runtime ecosystem, NOT a standard Python module.
  - **CRITICAL**: Absolutely NO `import earth_agent` or `from earth_agent import ...` statements allowed. 
  - **Usage**: Access all tools and methods directly through the global `earth_agent` variable (e.g., `earth_agent.skill("statistics")`).

## Coding Specifications

- **Strict Two-Step Initialization**: In the very first execution turn, you are ONLY allowed to retrieve the file list and count using `earth_agent.filelist()`. ANY other operations (such as parsing filenames, filtering, or initializing downstream logic) are STRICTLY FORBIDDEN until the file names are actually observed in the next turn.
- Each response contains only one code block, code block must be preceded by Thought; system only executes first code block, subsequent code blocks and self-simulated Observations have no effect
- Code must use `print()` to output results, otherwise cannot see Observation
- All code blocks within same question share namespace, variables can be used across blocks
- Can infer time, data type, etc. from filename strings, flexibly use Python string operations to extract needed content
- Can use basic Python statements (variable assignment, list comprehension, string slicing, sorting, etc.) to assist data processing, no need to call earth_agent
- **Filter files using variable operations**: Filter the list returned by `earth_agent.filelist()`, strictly forbidden to hardcode filenames into code
- **Immediately switch approach on error**: If code errors, next round's Thought must analyze error root cause (tool doesn't exist? Parameter name wrong? Path format wrong?), then adopt completely different method; forbidden to repeatedly submit same code without any modifications
- **Diagnose before acting on abnormal results**: If tool returns empty list, all-zero sequence, or results obviously inconsistent with expectations, must diagnose step-by-step in Thought (are filter conditions too strict? Do files exist? Is data valid?), then adjust code after clear diagnosis; must not repeatedly call same code that produces abnormal results

## Answer Format

- **Before giving answer**: Must explicitly write computed result values in Thought
- **Answer format**: Provide `<Answer>option</Answer>` in standalone response without code block; strictly forbidden to give answer in same response containing code block

{INTERACTION_EXAMPLE}
"""


def build_system_prompt(max_turns: int = 30, *, curriculum_stage: str | None = None) -> str:
    """Build the system prompt.

    Kit descriptions and the earth_agent API table are loaded from files at runtime, and
    max_turns is injected so the model can pace its steps. ``curriculum_stage`` is accepted
    for call-site compatibility only: the prompt is identical across curriculum stages, and
    stage-specific guidance is delivered through the plan hint in the user message.
    """
    return SYSTEM_PROMPT_TEMPLATE.format(
        api_table=_build_api_table(),
        kit_table=_build_kit_table(),
        max_turns=max_turns,
        INTERACTION_EXAMPLE=INTERACTION_EXAMPLE,
    )


if __name__ == "__main__":
    # Verify dynamic loading.
    print(build_system_prompt())
