"""
Tool registry: extract function objects and descriptions from raw EO tool files.
Uses AST parsing to extract @mcp.tool(description=...) descriptions with zero side effects,
and safely imports functions via mock argparse/FastMCP.
"""
import ast
import sys
import types
import importlib
from pathlib import Path
from typing import Callable, Dict, Optional
from unittest.mock import MagicMock

# Mapping from kit name to filename.
KIT_FILE_MAP = {
    "index": "Index.py",
    "inversion": "Inversion.py",
    "perception": "Perception.py",
    "analysis": "Analysis.py",
    "statistics": "Statistics.py",
}

# OpenClaw-RL tools directory.
TOOLS_DIR = Path(__file__).parent.parent / "agent" / "tools"

# Cache imported modules and parsed descriptions.
_module_cache: Dict[str, types.ModuleType] = {}
_description_cache: Dict[str, Dict[str, str]] = {}


def _parse_descriptions(kit: str) -> Dict[str, str]:
    """Parse a tool file with AST and extract all @mcp.tool(description=...) descriptions."""
    if kit in _description_cache:
        return _description_cache[kit]

    file_path = TOOLS_DIR / KIT_FILE_MAP[kit]
    source = file_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(file_path))

    descriptions = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for decorator in node.decorator_list:
            # Match @mcp.tool(description=...).
            if not isinstance(decorator, ast.Call):
                continue
            # Extract description from keyword arguments.
            for kw in decorator.keywords:
                if kw.arg == "description" and isinstance(kw.value, (ast.Constant, ast.JoinedStr)):
                    if isinstance(kw.value, ast.Constant):
                        descriptions[node.name] = kw.value.value
                    break
    _description_cache[kit] = descriptions
    return descriptions


def _import_tool_module(kit: str, temp_dir: Path) -> types.ModuleType:
    """
    Safely import a tool module.
    Mocks argparse.parse_known_args by injecting temp_dir and FastMCP with a pass-through decorator.
    """
    if kit in _module_cache:
        # Update TEMP_DIR in cached module.
        _module_cache[kit].TEMP_DIR = temp_dir
        return _module_cache[kit]

    # Ensure the tools directory is in sys.path for imports such as utils.py.
    tools_dir_str = str(TOOLS_DIR)
    if tools_dir_str not in sys.path:
        sys.path.insert(0, tools_dir_str)

    # Create mock argparse so parse_known_args returns the injected temp_dir.
    mock_args = MagicMock()
    mock_args.temp_dir = str(temp_dir)

    # Create mock FastMCP so @mcp.tool becomes a pass-through decorator.
    mock_mcp = MagicMock()
    mock_mcp.tool = lambda **kwargs: lambda fn: fn
    mock_mcp.run = MagicMock()

    # Create mock fastmcp module.
    mock_fastmcp_module = types.ModuleType("fastmcp")
    mock_fastmcp_module.FastMCP = lambda *a, **kw: mock_mcp

    # Inject mocks.
    original_fastmcp = sys.modules.get("fastmcp")
    sys.modules["fastmcp"] = mock_fastmcp_module

    import argparse as real_argparse
    original_parse = real_argparse.ArgumentParser.parse_known_args

    def mock_parse_known_args(self, args=None, namespace=None):
        return mock_args, []
    real_argparse.ArgumentParser.parse_known_args = mock_parse_known_args

    try:
        # Use a unique module name to avoid conflicts.
        module_name = f"eo_tools_{kit}"
        file_path = TOOLS_DIR / KIT_FILE_MAP[kit]
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)

        # Ensure TEMP_DIR is a Path object.
        module.TEMP_DIR = temp_dir
        _module_cache[kit] = module
        return module
    finally:
        # Restore original implementations.
        real_argparse.ArgumentParser.parse_known_args = original_parse
        if original_fastmcp is not None:
            sys.modules["fastmcp"] = original_fastmcp
        else:
            sys.modules.pop("fastmcp", None)


def get_tool_description(kit: str, tool_name: str) -> str:
    """Get the full description for a tool using pure AST parsing without code execution."""
    if kit not in KIT_FILE_MAP:
        raise ValueError(f"Unknown kit: {kit}, available: {list(KIT_FILE_MAP.keys())}")
    descriptions = _parse_descriptions(kit)
    if tool_name not in descriptions:
        available = list(descriptions.keys())
        raise ValueError(f"Tool '{tool_name}' not found in kit '{kit}', available: {available}")
    return descriptions[tool_name]


def get_tool_function(kit: str, tool_name: str, temp_dir: Path) -> Callable:
    """Get the callable function object for a specified tool."""
    if kit not in KIT_FILE_MAP:
        raise ValueError(f"Unknown kit: {kit}, available: {list(KIT_FILE_MAP.keys())}")
    module = _import_tool_module(kit, temp_dir)
    fn = getattr(module, tool_name, None)
    if fn is None or not callable(fn):
        available = list(_parse_descriptions(kit).keys())
        raise ValueError(f"Tool function '{tool_name}' not found in kit '{kit}', available: {available}")
    return fn


def list_tools(kit: str) -> list[str]:
    """List all tool names in the specified kit."""
    if kit not in KIT_FILE_MAP:
        raise ValueError(f"Unknown kit: {kit}, available: {list(KIT_FILE_MAP.keys())}")
    return list(_parse_descriptions(kit).keys())


def list_kits() -> list[str]:
    """List all available kits."""
    return list(KIT_FILE_MAP.keys())
