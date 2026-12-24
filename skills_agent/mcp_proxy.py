"""
FastMCP proxy server: converge 109 EO tools into 4 proxy tools.
Launch: python mcp_proxy.py --temp_dir /path/to/output

Working directory convention:
  EO tool functions use paths relative to the OpenClaw repository root
  (for example, benchmark/data/question2). Therefore, this process switches
  to the repository root on startup so the original tool scripts keep working.
"""
import os
import sys
import json
import argparse
from pathlib import Path

# Switch to the repository root so tool relative paths such as benchmark/data/... resolve correctly.
OPENCLAW_DIR = Path(__file__).parent.parent
SKILLS_AGENT_DIR = Path(__file__).parent
os.chdir(OPENCLAW_DIR)
# Ensure tool_registry can be imported by adding skills_agent/ to sys.path.
sys.path.insert(0, str(Path(__file__).parent))

from fastmcp import FastMCP
from tool_registry import get_tool_function, get_tool_description, list_tools, list_kits

mcp = FastMCP()

parser = argparse.ArgumentParser()
parser.add_argument("--temp_dir", type=str, required=True)
args, _ = parser.parse_known_args()

TEMP_DIR = Path(args.temp_dir)
TEMP_DIR.mkdir(parents=True, exist_ok=True)


@mcp.tool(description="""Call an EO tool to perform Earth observation computation.

Args:
    kit (str): Kit name, options: index/inversion/perception/analysis/statistics
    tool_name (str): Tool function name
    args_json (str): Parameters in JSON string format, e.g., '{"input_nir_paths": [...], "output_paths": [...]}'

Returns:
    str: Tool execution result
""")
def call_eo_tool(kit: str, tool_name: str, args_json: str) -> str:
    """Call an EO tool in the specified kit."""
    try:
        # Validate kit.
        valid_kits = list_kits()
        if kit not in valid_kits:
            return f"Error: Unknown kit '{kit}', available: {valid_kits}"

        # Parse arguments.
        try:
            kwargs = json.loads(args_json)
        except json.JSONDecodeError as e:
            return f"Error: args_json is not valid JSON: {e}"

        if not isinstance(kwargs, dict):
            return f"Error: args_json should be a JSON object, actual type: {type(kwargs).__name__}"

        # Get and call the tool function.
        fn = get_tool_function(kit, tool_name, TEMP_DIR)
        result = fn(**kwargs)
        return str(result)

    except ValueError as e:
        return f"Error: {e}"
    except TypeError as e:
        return f"Parameter error: {e}"
    except Exception as e:
        return f"Execution exception ({type(e).__name__}): {e}"


@mcp.tool(description="""View detailed documentation for an EO tool, including parameter descriptions and return values.

Args:
    kit (str): Kit name, options: index/inversion/perception/analysis/statistics
    tool_name (str): Tool function name

Returns:
    str: Complete documentation for the tool
""")
def tool_doc(kit: str, tool_name: str) -> str:
    """View detailed documentation for the specified tool."""
    try:
        doc = get_tool_description(kit, tool_name)
        # Append output_path guidance to prevent the LLM from writing outputs into the input data directory.
        doc += (
            "\n\nNOTE: If this tool has an `output_path` parameter, it must be a SHORT relative path "
            "like \"questionN/result.tif\" - do NOT use the input data directory as output path. "
            "The system will automatically prepend the correct output base directory."
        )
        return doc
    except ValueError as e:
        return f"Error: {e}"


@mcp.tool(description="""Return a list of complete file paths in the specified directory.

Args:
    dir_path (str): Directory path, e.g., "benchmark/data/question2"

Returns:
    list[str]: Complete path for each file in the directory (dir_path/filename), excluding hidden files.
               Returned paths can be directly passed to other tools' input_path parameters.
               Example: ["benchmark/data/question2/file_a.tif", "benchmark/data/question2/file_b.tif"]
""")
def get_filelist(dir_path: str) -> list:
    """Return a list of complete file paths in the specified directory."""
    path = Path(dir_path)
    if path.is_dir():
        return sorted([
            str(path / f) for f in os.listdir(path)
            if not f.startswith(".")
        ])

    # Compatibility fallback: callers may pass a logical subset name while files live in the parent directory.
    parent = path.parent
    if parent.is_dir():
        prefix = path.name
        matched = sorted([
            str(child) for child in parent.iterdir()
            if child.is_file()
            and not child.name.startswith(".")
            and (child.name.startswith(prefix) or f"_{prefix}_" in child.name)
        ])
        if matched:
            return matched

    return []


# Kit name to SKILL.md file mapping.
_KIT_SKILL_MAP = {
    "index":      "eo-index",
    "inversion":  "eo-inversion",
    "perception": "eo-perception",
    "analysis":   "eo-analysis",
    "statistics": "eo-statistics",
}


@mcp.tool(description="""Read Skill documentation for the specified kit to get names and descriptions of all available tools in that kit.

Call this tool before calling tool_doc or call_eo_tool to learn which tools are available in the kit.

Args:
    kit (str): Kit name, options: index/inversion/perception/analysis/statistics

Returns:
    str: Complete tool list documentation for the kit in Markdown format
""")
def read_skill(kit: str) -> str:
    """Read Skill documentation for the specified kit."""
    if kit not in _KIT_SKILL_MAP:
        valid = list(_KIT_SKILL_MAP.keys())
        return f"Error: Unknown kit '{kit}', available: {valid}"
    skill_dir = SKILLS_AGENT_DIR / ".claude" / "skills" / _KIT_SKILL_MAP[kit] / "SKILL.md"
    if not skill_dir.exists():
        return f"Error: Skill documentation not found: {skill_dir}"
    return skill_dir.read_text(encoding="utf-8")


if __name__ == "__main__":
    mcp.run()
