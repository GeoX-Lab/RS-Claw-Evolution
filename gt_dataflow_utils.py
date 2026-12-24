from __future__ import annotations

import ast
import fnmatch
import importlib
import re
from typing import Any

_GT_DATAFLOW_OUTPUT_ARG_NAMES = {"output_path", "output_paths", "output_path_list", "save_name", "save_path"}
_FILE_PATH_EXTENSIONS = (
    ".tif",
    ".tiff",
    ".vrt",
    ".img",
    ".nc",
    ".csv",
    ".json",
    ".txt",
    ".npy",
    ".npz",
    ".shp",
    ".geojson",
    ".gpkg",
    ".xml",
    ".dat",
    ".bin",
)
_FILE_PATH_VAR_MARKERS = ("path", "paths", "file", "files", "raster", "image", "images", "tif", "tiff", "vrt", "mask")


def normalize_plan_tools(raw: object) -> list[str]:
    if isinstance(raw, list):
        values = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        values = re.split(r"[\n,]+", text)
    else:
        return []

    ordered: list[str] = []
    seen: set[str] = set()
    for item in values:
        tool_name = str(item or "").strip()
        if not tool_name or tool_name in seen:
            continue
        seen.add(tool_name)
        ordered.append(tool_name)
    return ordered


def normalize_toolkit_mapping(raw: object) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    mapping: dict[str, str] = {}
    for tool_name, kit_name in raw.items():
        normalized_tool_name = str(tool_name or "").strip()
        normalized_kit_name = str(kit_name or "").strip()
        if not normalized_tool_name or not normalized_kit_name:
            continue
        mapping[normalized_tool_name] = normalized_kit_name
    return mapping


def _ordered_unique(values) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for value in values:
        cleaned = str(value or "").strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        ordered.append(cleaned)
    return ordered


def _normalize_family_key(value: str) -> str:
    return str(value or "").strip().lower()


def _normalize_pathlike_token(value: str) -> str:
    normalized = str(value or "").strip().strip("\"'")
    return normalized.rstrip(",;")


def _path_key(value: str) -> str:
    return _normalize_pathlike_token(value).replace("\\", "/").lower()


def _path_basename_key(value: str) -> str:
    normalized = _normalize_pathlike_token(value)
    if not normalized:
        return ""
    leaf = normalized.replace("\\", "/").split("/")[-1].lower()
    return leaf


def _dataflow_family_key(value: str) -> str:
    return _path_basename_key(value)


def _tool_output_family_key(tool_name: str) -> str:
    cleaned = str(tool_name or "").strip()
    return f"toolout:{cleaned}" if cleaned else ""


def _family_key_matches(expected: str, candidate: str) -> bool:
    normalized_expected = _normalize_family_key(expected)
    normalized_candidate = _normalize_family_key(candidate)
    if not normalized_expected or not normalized_candidate:
        return False
    if normalized_expected == normalized_candidate:
        return True
    if normalized_expected.startswith("glob:"):
        return fnmatch.fnmatch(normalized_candidate, normalized_expected.split(":", 1)[1])
    if normalized_candidate.startswith("glob:"):
        return fnmatch.fnmatch(normalized_expected, normalized_candidate.split(":", 1)[1])
    return False


def _family_keys_covered(expected_values, observed_values) -> bool:
    observed = [_normalize_family_key(item) for item in observed_values if _normalize_family_key(item)]
    if not observed:
        return False
    for expected in expected_values:
        normalized_expected = _normalize_family_key(expected)
        if not normalized_expected:
            continue
        if not any(_family_key_matches(normalized_expected, candidate) for candidate in observed):
            return False
    return True


def _extract_pathlike_values(value: object) -> list[str]:
    extracted: list[str] = []

    def _extract_from_text(text: str) -> None:
        normalized = _normalize_pathlike_token(text)
        if not normalized:
            return
        if _looks_like_file_path_literal(normalized):
            extracted.append(normalized)
            return

        for quoted in re.findall(r"['\"]([^'\"]+)['\"]", normalized):
            candidate = _normalize_pathlike_token(quoted)
            if candidate and _looks_like_file_path_literal(candidate):
                extracted.append(candidate)

        ext_pattern = "|".join(re.escape(ext.lstrip(".")) for ext in _FILE_PATH_EXTENSIONS)
        path_pattern = re.compile(
            rf"(?i)(?:[A-Za-z]:[\\/]|/)[^,\]\)\}}\r\n;'\"]+?\.(?:{ext_pattern})"
        )
        for match in path_pattern.finditer(normalized):
            candidate = _normalize_pathlike_token(match.group(0))
            if candidate and _looks_like_file_path_literal(candidate):
                extracted.append(candidate)

    def _visit(obj: object) -> None:
        if isinstance(obj, str):
            _extract_from_text(obj)
            return
        if isinstance(obj, dict):
            for nested in obj.values():
                _visit(nested)
            return
        if isinstance(obj, (list, tuple, set)):
            for nested in obj:
                _visit(nested)

    _visit(value)
    return _ordered_unique(extracted)


def _extract_assigned_names_from_target(target: ast.AST) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        names: set[str] = set()
        for elt in target.elts:
            names.update(_extract_assigned_names_from_target(elt))
        return names
    if isinstance(target, ast.Starred):
        return _extract_assigned_names_from_target(target.value)
    return set()


def _extract_container_names_from_target(target: ast.AST) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, ast.Subscript):
        return _extract_container_names_from_target(target.value)
    if isinstance(target, (ast.Tuple, ast.List)):
        names: set[str] = set()
        for elt in target.elts:
            names.update(_extract_container_names_from_target(elt))
        return names
    if isinstance(target, ast.Starred):
        return _extract_container_names_from_target(target.value)
    return set()


def _extract_container_names_from_expr(node: ast.AST) -> set[str]:
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, ast.Subscript):
        return _extract_container_names_from_expr(node.value)
    return set()


def _extract_target_name_slots(target: ast.AST) -> list[set[str]] | None:
    if isinstance(target, ast.Name):
        return [{target.id}]
    if isinstance(target, ast.Starred):
        return _extract_target_name_slots(target.value)
    if isinstance(target, (ast.Tuple, ast.List)):
        slots: list[set[str]] = []
        for elt in target.elts:
            nested = _extract_target_name_slots(elt)
            if nested is None:
                return None
            merged: set[str] = set()
            for item in nested:
                merged.update(item)
            slots.append(merged)
        return slots
    return None


def _unwrap_iter_source(node: ast.AST) -> ast.AST:
    current = node
    while (
        isinstance(current, ast.Call)
        and isinstance(current.func, ast.Name)
        and current.func.id in {"sorted", "list", "tuple", "set", "iter"}
        and len(current.args) >= 1
    ):
        current = current.args[0]
    return current


def _extract_statement_target_names(stmt: ast.stmt) -> set[str]:
    if isinstance(stmt, ast.Assign):
        names: set[str] = set()
        for target in stmt.targets:
            names.update(_extract_assigned_names_from_target(target))
        return names
    if isinstance(stmt, ast.AnnAssign):
        return _extract_assigned_names_from_target(stmt.target)
    return set()


def _extract_statement_target_container_names(stmt: ast.stmt) -> set[str]:
    if isinstance(stmt, ast.Assign):
        names: set[str] = set()
        for target in stmt.targets:
            names.update(_extract_container_names_from_target(target))
        return names
    if isinstance(stmt, ast.AnnAssign):
        return _extract_container_names_from_target(stmt.target)
    return set()


def _extract_name_ids(node: ast.AST) -> set[str]:
    return {
        child.id
        for child in ast.walk(node)
        if isinstance(child, ast.Name) and child.id != "earth_agent"
    }


def _is_numeric_scalar(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _expr_has_numeric_signal(node: ast.AST, numeric_var_names: set[str]) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and _is_numeric_scalar(child.value):
            return True
        if isinstance(child, ast.Name) and child.id in numeric_var_names:
            return True
    return False


def _extract_string_literals(node: ast.AST) -> set[str]:
    literals: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and isinstance(child.value, str):
            text = child.value.strip()
            if text:
                literals.add(text)
    return literals


def _string_template_from_ast(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return str(node.value)
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append(str(value.value))
            elif isinstance(value, ast.FormattedValue):
                parts.append("*")
            else:
                return None
        return "".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _string_template_from_ast(node.left)
        right = _string_template_from_ast(node.right)
        if left is None or right is None:
            return None
        return left + right
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "format"
    ):
        base = _string_template_from_ast(node.func.value)
        if base is None:
            return None
        return re.sub(r"\{[^{}]*\}", "*", base)
    return None


def _extract_pathlike_string_templates(node: ast.AST) -> set[str]:
    templates: set[str] = set()
    for child in ast.walk(node):
        template = _string_template_from_ast(child)
        if template:
            cleaned = template.strip()
            if cleaned:
                templates.add(cleaned)
    return templates


def _name_looks_pathish(name: str) -> bool:
    lowered = str(name or "").strip().lower()
    if not lowered:
        return False
    return any(marker in lowered for marker in ("dir", "path", "file", "files", "root", "folder"))


def _node_has_pathish_signal(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and _name_looks_pathish(child.id):
            return True
        if isinstance(child, ast.Attribute) and _name_looks_pathish(child.attr):
            return True
        if isinstance(child, ast.Constant) and isinstance(child.value, str):
            text = child.value.strip().lower()
            if "/" in text or "\\" in text or text.endswith(_FILE_PATH_EXTENSIONS):
                return True
    return False


def _node_builds_dynamic_path(node: ast.AST) -> bool:
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in {"str", "Path", "PurePath"}:
            return any(_node_builds_dynamic_path(arg) for arg in node.args)
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "join"
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "path"
        ):
            return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _node_has_pathish_signal(node)
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        return _node_builds_dynamic_path(node.elt)
    if isinstance(node, ast.Tuple):
        return any(_node_builds_dynamic_path(elt) for elt in node.elts)
    return False


def _dynamic_file_family_keys(value: ast.AST, var_families: dict[str, set[str]]) -> list[str]:
    if not _node_builds_dynamic_path(value):
        return []

    inherited = [
        family_key
        for name in sorted(_extract_name_ids(value))
        for family_key in sorted(var_families.get(name, set()))
        if not str(family_key).startswith("var:")
    ]
    if inherited:
        return _ordered_unique(inherited)
    return ["glob:*"]


def _looks_like_file_path_literal(value: str) -> bool:
    normalized = str(value or "").strip().strip("\"'")
    if not normalized:
        return False
    if any(marker in normalized for marker in ("{", "}", "*")):
        return False
    lowered = normalized.lower()
    if lowered in _FILE_PATH_EXTENSIONS:
        return False
    return lowered.endswith(_FILE_PATH_EXTENSIONS)


def _looks_like_file_path_template(value: str) -> bool:
    normalized = str(value or "").strip().strip("\"'")
    if not normalized or "*" not in normalized:
        return False
    return normalized.lower().endswith(_FILE_PATH_EXTENSIONS)


def _looks_like_file_var_name(name: str) -> bool:
    lowered = str(name or "").strip().lower()
    if not lowered:
        return False
    return any(marker in lowered for marker in _FILE_PATH_VAR_MARKERS)


def _literal_file_family_keys(value: ast.AST) -> list[str]:
    return _ordered_unique(
        _dataflow_family_key(item)
        for item in _extract_string_literals(value)
        if _looks_like_file_path_literal(item)
    )


def _template_file_family_keys(value: ast.AST) -> list[str]:
    return _ordered_unique(
        f"glob:{_dataflow_family_key(item)}"
        for item in _extract_pathlike_string_templates(value)
        if _looks_like_file_path_template(item)
    )


def _expr_file_family_keys(value: ast.AST, var_families: dict[str, set[str]]) -> list[str]:
    keys: list[str] = []
    keys.extend(_literal_file_family_keys(value))
    keys.extend(_template_file_family_keys(value))
    keys.extend(_dynamic_file_family_keys(value, var_families))
    for name in sorted(_extract_name_ids(value)):
        keys.extend(sorted(var_families.get(name, set())))
    return _ordered_unique(keys)


def _assign_var_families(
    target_names: set[str],
    families: list[str],
    var_families: dict[str, set[str]],
) -> None:
    if not target_names or not families:
        return
    family_set = set(families)
    for name in target_names:
        var_families.setdefault(name, set()).update(family_set)


def _expr_source_tool_names(value: ast.AST, var_source_tools: dict[str, set[str]]) -> list[str]:
    return _ordered_unique(
        tool_name
        for name in sorted(_extract_name_ids(value))
        for tool_name in sorted(var_source_tools.get(name, set()))
    )


def _assign_var_source_tools(
    target_names: set[str],
    source_tools: list[str],
    var_source_tools: dict[str, set[str]],
) -> None:
    if not target_names or not source_tools:
        return
    source_tool_set = set(source_tools)
    for name in target_names:
        var_source_tools.setdefault(name, set()).update(source_tool_set)


def _expr_provenance_tokens(value: ast.AST, var_provenance_tokens: dict[str, set[str]]) -> list[str]:
    return _normalize_provenance_tokens(
        token
        for name in sorted(_extract_name_ids(value))
        for token in sorted(var_provenance_tokens.get(name, set()))
    )


def _assign_var_provenance_tokens(
    target_names: set[str],
    provenance_tokens: list[str],
    var_provenance_tokens: dict[str, set[str]],
) -> None:
    if not target_names or not provenance_tokens:
        return
    provenance_token_set = set(_normalize_provenance_tokens(provenance_tokens))
    for name in target_names:
        var_provenance_tokens.setdefault(name, set()).update(provenance_token_set)


def _select_inferred_family_targets(
    target_names: set[str],
    target_container_names: set[str],
) -> set[str]:
    selected = {
        name for name in target_names
        if _looks_like_file_var_name(name)
    }
    selected.update(name for name in target_container_names if name not in target_names)
    return selected


def _expr_has_direct_file_signal(value: ast.AST, var_families: dict[str, set[str]]) -> bool:
    return bool(
        _literal_file_family_keys(value)
        or _template_file_family_keys(value)
        or _dynamic_file_family_keys(value, var_families)
        or any(var_families.get(name) for name in _extract_name_ids(value))
    )


def _file_family_args_for_call(
    node: ast.Call,
    var_families: dict[str, set[str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    positional: list[dict[str, Any]] = []
    keywords: list[dict[str, Any]] = []
    if isinstance(node.func, ast.Attribute):
        receiver_families = _expr_file_family_keys(node.func.value, var_families)
        if receiver_families:
            positional.append(
                {
                    "arg_index": -1,
                    "arg_name": "<receiver>",
                    "family_keys": receiver_families,
                }
            )
    for index, arg in enumerate(node.args):
        families = _expr_file_family_keys(arg, var_families)
        if families:
            positional.append(
                {
                    "arg_index": index,
                    "arg_name": None,
                    "family_keys": families,
                }
            )
    for keyword in node.keywords:
        families = _expr_file_family_keys(keyword.value, var_families)
        if families:
            keywords.append(
                {
                    "arg_index": None,
                    "arg_name": keyword.arg,
                    "family_keys": families,
                }
            )
    return positional, keywords


def _split_call_input_output_families(
    node: ast.Call,
    target_names: set[str],
    var_families: dict[str, set[str]],
) -> tuple[list[str], list[str]]:
    positional, keywords = _file_family_args_for_call(node, var_families)
    output_family_keys: list[str] = []
    input_family_keys: list[str] = []

    for item in keywords:
        if item.get("arg_name") in _GT_DATAFLOW_OUTPUT_ARG_NAMES:
            output_family_keys.extend(item["family_keys"])
        else:
            input_family_keys.extend(item["family_keys"])

    positional_inputs = list(positional)
    if target_names and not output_family_keys and positional and len(node.args) >= 2:
        output_item = positional[-1]
        output_family_keys.extend(output_item["family_keys"])
        positional_inputs = positional[:-1]

    for item in positional_inputs:
        input_family_keys.extend(item["family_keys"])

    if target_names and not output_family_keys:
        for name in sorted(target_names):
            if _looks_like_file_var_name(name):
                output_family_keys.append(f"var:{name.lower()}")

    return _ordered_unique(input_family_keys), _ordered_unique(output_family_keys)


def _call_has_numeric_non_output_inputs(node: ast.Call, numeric_var_names: set[str]) -> bool:
    for arg in node.args:
        if _expr_has_numeric_signal(arg, numeric_var_names):
            return True
    for keyword in node.keywords:
        if keyword.arg in _GT_DATAFLOW_OUTPUT_ARG_NAMES:
            continue
        if _expr_has_numeric_signal(keyword.value, numeric_var_names):
            return True
    return False


def _extract_call_name_from_ast(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return "<call>"


def _extract_tool_name_from_earth_agent_call(node: ast.Call) -> str | None:
    func = node.func
    if not (
        isinstance(func, ast.Attribute)
        and func.attr == "call"
        and isinstance(func.value, ast.Name)
        and func.value.id == "earth_agent"
    ):
        return None

    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
        tool_name = node.args[1].value.strip()
        return tool_name or None

    for keyword in node.keywords:
        if keyword.arg == "tool_name" and isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, str):
            tool_name = keyword.value.value.strip()
            return tool_name or None
    return None


def _iter_ordered_statements(statements: list[ast.stmt]):
    for stmt in statements:
        yield stmt
        nested_blocks: list[list[ast.stmt]] = []
        if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
            nested_blocks.extend([stmt.body, stmt.orelse])
        elif isinstance(stmt, ast.If):
            nested_blocks.extend([stmt.body, stmt.orelse])
        elif isinstance(stmt, ast.Try):
            nested_blocks.extend([stmt.body, stmt.orelse, stmt.finalbody])
            nested_blocks.extend(handler.body for handler in stmt.handlers)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            nested_blocks.append(stmt.body)
        for block in nested_blocks:
            yield from _iter_ordered_statements(block)


def _load_known_tool_names(
    *,
    plan_tools: object = None,
    toolkit: object = None,
    known_tool_names: set[str] | None = None,
) -> set[str]:
    names: set[str] = set(str(item).strip() for item in (known_tool_names or set()) if str(item).strip())
    names.update(normalize_plan_tools(plan_tools))
    names.update(normalize_toolkit_mapping(toolkit).keys())
    if names:
        return names

    for module_name in ("skills_agent.tool_registry", "tool_registry"):
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        list_kits = getattr(module, "list_kits", None)
        list_tools = getattr(module, "list_tools", None)
        if list_kits is None or list_tools is None:
            continue
        try:
            for kit_name in list_kits():
                for tool_name in list_tools(kit_name):
                    cleaned = str(tool_name or "").strip()
                    if cleaned:
                        names.add(cleaned)
        except Exception:
            continue
    return names


def _extract_dataflow_tool_name(
    node: ast.Call,
    known_tool_names: set[str],
) -> str | None:
    earth_tool_name = _extract_tool_name_from_earth_agent_call(node)
    if earth_tool_name:
        return earth_tool_name

    if isinstance(node.func, ast.Name):
        call_name = node.func.id
        if call_name in known_tool_names:
            return call_name
    return None


def _normalize_step_file_families(family_keys: list[str]) -> list[str]:
    return [
        family_key
        for family_key in _ordered_unique(family_keys)
        if not str(family_key).startswith("var:")
        and not str(family_key).startswith("toolout:")
    ]


def _normalize_tool_name_list(tool_names: list[str]) -> list[str]:
    return _ordered_unique(str(tool_name or "").strip() for tool_name in tool_names)


def _normalize_provenance_tokens(tokens: list[str]) -> list[str]:
    return _ordered_unique(str(token or "").strip() for token in tokens)


def _split_top_level_segments(value: str, *, separator: str = ";") -> list[str]:
    text = str(value or "")
    if not text:
        return []

    parts: list[str] = []
    current: list[str] = []
    depth = 0
    for char in text:
        if char == "(":
            depth += 1
        elif char == ")" and depth > 0:
            depth -= 1
        if char == separator and depth == 0:
            segment = "".join(current).strip()
            if segment:
                parts.append(segment)
            current = []
            continue
        current.append(char)

    segment = "".join(current).strip()
    if segment:
        parts.append(segment)
    return parts


def _parse_provenance_token(token: str) -> dict[str, Any] | None:
    text = str(token or "").strip()
    if not text:
        return None

    saw_prefix = False
    while text.startswith("prov:"):
        text = text[5:]
        saw_prefix = True
    if not saw_prefix or not text:
        return None

    if "(" not in text:
        return {
            "tool_name": text.strip(),
            "src_family_keys": [],
            "upstream_tokens": [],
        }

    if not text.endswith(")"):
        return None

    open_index = text.find("(")
    tool_name = text[:open_index].strip()
    payload = text[open_index + 1 : -1].strip()
    if not tool_name:
        return None
    if not payload:
        return {
            "tool_name": tool_name,
            "src_family_keys": [],
            "upstream_tokens": [],
        }

    src_family_keys: list[str] = []
    upstream_tokens: list[str] = []
    for item in _split_top_level_segments(payload):
        if item.startswith("src:"):
            src_family_keys.append(item[4:])
            continue
        if item.startswith("prov:"):
            upstream_tokens.append(item)
            continue
        return None

    return {
        "tool_name": tool_name,
        "src_family_keys": _ordered_unique(src_family_keys),
        "upstream_tokens": _normalize_provenance_tokens(upstream_tokens),
    }


def _provenance_token_matches(expected: str, candidate: str) -> bool:
    normalized_expected = str(expected or "").strip().lower()
    normalized_candidate = str(candidate or "").strip().lower()
    if not normalized_expected or not normalized_candidate:
        return False
    if normalized_expected == normalized_candidate:
        return True

    parsed_expected = _parse_provenance_token(normalized_expected)
    parsed_candidate = _parse_provenance_token(normalized_candidate)
    if parsed_expected is None or parsed_candidate is None:
        return False
    if parsed_expected["tool_name"] != parsed_candidate["tool_name"]:
        return False

    expected_src_family_keys = list(parsed_expected.get("src_family_keys") or [])
    if expected_src_family_keys and not _family_keys_covered(
        expected_src_family_keys,
        parsed_candidate.get("src_family_keys") or [],
    ):
        return False

    expected_upstream_tokens = list(parsed_expected.get("upstream_tokens") or [])
    if expected_upstream_tokens and not _provenance_tokens_covered(
        expected_upstream_tokens,
        parsed_candidate.get("upstream_tokens") or [],
    ):
        return False

    return True


def _provenance_tokens_covered(expected_values, observed_values) -> bool:
    observed = [str(item or "").strip() for item in observed_values if str(item or "").strip()]
    if not observed:
        return False
    for expected in expected_values:
        normalized_expected = str(expected or "").strip()
        if not normalized_expected:
            continue
        if not any(_provenance_token_matches(normalized_expected, candidate) for candidate in observed):
            return False
    return True


def _build_provenance_token(
    tool_name: str,
    *,
    input_family_keys: list[str],
    input_provenance_tokens: list[str],
) -> str:
    normalized_tool_name = str(tool_name or "").strip()
    if not normalized_tool_name:
        return ""

    normalized_input_provenance_tokens = _normalize_provenance_tokens(input_provenance_tokens)
    normalized_input_family_keys = [
        _normalize_family_key(family_key)
        for family_key in _normalize_step_file_families(input_family_keys)
        if _normalize_family_key(family_key)
    ]

    payload_parts: list[str] = []
    if normalized_input_provenance_tokens:
        payload_parts.extend(normalized_input_provenance_tokens)
    else:
        payload_parts.extend(f"src:{family_key}" for family_key in normalized_input_family_keys)

    if not payload_parts:
        return f"prov:{normalized_tool_name}"
    return f"prov:{normalized_tool_name}({';'.join(payload_parts)})"


def _aggregate_gt_dataflow_steps_by_tool(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered_tool_names: list[str] = []
    aggregated_by_tool: dict[str, dict[str, Any]] = {}

    for step in steps:
        call_name = str(step.get("call_name") or "").strip()
        if not call_name:
            continue
        if call_name not in aggregated_by_tool:
            ordered_tool_names.append(call_name)
            aggregated_by_tool[call_name] = {
                "call_name": call_name,
                "target_names": [],
                "input_family_keys": [],
                "input_source_tools": [],
                "input_provenance_tokens": [],
                "output_family_keys": [],
                "output_provenance_tokens": [],
                "referenced_var_names": [],
                "has_numeric_non_output_inputs": False,
                "requires_terminal_success": False,
                "source_call_count": 0,
                "source_labels": [],
            }
        item = aggregated_by_tool[call_name]
        item["target_names"] = _ordered_unique(
            list(item["target_names"]) + list(step.get("target_names") or [])
        )
        item["input_family_keys"] = _ordered_unique(
            list(item["input_family_keys"]) + list(step.get("input_family_keys") or [])
        )
        item["input_source_tools"] = _normalize_tool_name_list(
            list(item["input_source_tools"]) + list(step.get("input_source_tools") or [])
        )
        item["input_provenance_tokens"] = _normalize_provenance_tokens(
            list(item["input_provenance_tokens"]) + list(step.get("input_provenance_tokens") or [])
        )
        item["output_family_keys"] = _ordered_unique(
            list(item["output_family_keys"]) + list(step.get("output_family_keys") or [])
        )
        item["output_provenance_tokens"] = _normalize_provenance_tokens(
            list(item["output_provenance_tokens"]) + list(step.get("output_provenance_tokens") or [])
        )
        item["referenced_var_names"] = _ordered_unique(
            list(item["referenced_var_names"]) + list(step.get("referenced_var_names") or [])
        )
        item["has_numeric_non_output_inputs"] = bool(
            item["has_numeric_non_output_inputs"] or step.get("has_numeric_non_output_inputs")
        )
        item["requires_terminal_success"] = bool(
            item["requires_terminal_success"] or step.get("requires_terminal_success")
        )
        item["source_call_count"] = int(item["source_call_count"]) + 1
        item["source_labels"] = _ordered_unique(
            list(item["source_labels"]) + [str(step.get("label") or "")]
        )

    aggregated_steps: list[dict[str, Any]] = []
    for step_index, call_name in enumerate(ordered_tool_names, start=1):
        item = aggregated_by_tool[call_name]
        output_family_keys = _ordered_unique(item["output_family_keys"])
        kind = "produce" if output_family_keys else "consume"
        requires_terminal_success = bool(item["requires_terminal_success"])
        aggregated_steps.append(
            {
                "kind": kind,
                "call_name": call_name,
                "label": f"{kind}:{call_name}:{step_index}",
                "target_names": list(item["target_names"]),
                "input_family_keys": list(item["input_family_keys"]),
                "input_source_tools": list(item["input_source_tools"]),
                "input_provenance_tokens": list(item["input_provenance_tokens"]),
                "output_family_keys": output_family_keys,
                "output_provenance_tokens": list(item["output_provenance_tokens"]),
                "referenced_var_names": list(item["referenced_var_names"]),
                "has_numeric_non_output_inputs": bool(item["has_numeric_non_output_inputs"]),
                "completion_rule": (
                    "dataflow_and_terminal_success"
                    if requires_terminal_success
                    else "dataflow_only"
                ),
                "requires_terminal_success": requires_terminal_success,
                "source_call_count": int(item["source_call_count"]),
                "source_labels": list(item["source_labels"]),
            }
        )
    return aggregated_steps


def extract_gt_dataflow_steps(
    gt_code: str,
    *,
    plan_tools: object = None,
    toolkit: object = None,
    known_tool_names: set[str] | None = None,
    pre_computed_steps: object = None,
) -> list[dict[str, Any]]:
    # Use pre-computed steps if available (from train.json gt_dataflow_steps)
    if pre_computed_steps and isinstance(pre_computed_steps, list) and len(pre_computed_steps) > 0:
        return list(pre_computed_steps)

    text = str(gt_code or "").strip()
    if not text:
        return []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []

    resolved_known_tool_names = _load_known_tool_names(
        plan_tools=plan_tools,
        toolkit=toolkit,
        known_tool_names=known_tool_names,
    )

    top_level_statements = tree.body
    if len(top_level_statements) == 1 and isinstance(top_level_statements[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        ordered_statements = list(_iter_ordered_statements(top_level_statements[0].body))
    else:
        ordered_statements = list(_iter_ordered_statements(top_level_statements))

    var_families: dict[str, set[str]] = {}
    var_source_tools: dict[str, set[str]] = {}
    var_provenance_tokens: dict[str, set[str]] = {}
    numeric_var_names: set[str] = set()
    raw_steps: list[dict[str, Any]] = []

    def _append_step(kind: str, call_name: str, **payload):
        step_index = len(raw_steps) + 1
        raw_steps.append(
            {
                "kind": kind,
                "call_name": call_name,
                "label": f"{kind}:{call_name}:{step_index}",
                **payload,
            }
        )

    for stmt in ordered_statements:
        target_names = _extract_statement_target_names(stmt)
        target_container_names = _extract_statement_target_container_names(stmt)
        call_node: ast.Call | None = None

        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            iter_target_names = _extract_assigned_names_from_target(stmt.target)
            target_name_slots = _extract_target_name_slots(stmt.target)
            iter_source = _unwrap_iter_source(stmt.iter)
            iter_assigned = False
            if (
                isinstance(iter_source, ast.Call)
                and isinstance(iter_source.func, ast.Name)
                and iter_source.func.id == "zip"
                and target_name_slots is not None
                and len(target_name_slots) == len(iter_source.args)
            ):
                for slot_names, arg in zip(target_name_slots, iter_source.args):
                    slot_families = _expr_file_family_keys(arg, var_families)
                    _assign_var_families(slot_names, slot_families, var_families)
                    slot_source_tools = _expr_source_tool_names(arg, var_source_tools)
                    _assign_var_source_tools(slot_names, slot_source_tools, var_source_tools)
                    slot_provenance_tokens = _expr_provenance_tokens(arg, var_provenance_tokens)
                    _assign_var_provenance_tokens(slot_names, slot_provenance_tokens, var_provenance_tokens)
                iter_assigned = True
            elif (
                isinstance(iter_source, ast.Call)
                and isinstance(iter_source.func, ast.Attribute)
                and iter_source.func.attr == "items"
                and target_name_slots is not None
                and len(target_name_slots) >= 2
            ):
                value_families = _expr_file_family_keys(iter_source.func.value, var_families)
                _assign_var_families(target_name_slots[1], value_families, var_families)
                value_source_tools = _expr_source_tool_names(iter_source.func.value, var_source_tools)
                _assign_var_source_tools(target_name_slots[1], value_source_tools, var_source_tools)
                value_provenance_tokens = _expr_provenance_tokens(iter_source.func.value, var_provenance_tokens)
                _assign_var_provenance_tokens(target_name_slots[1], value_provenance_tokens, var_provenance_tokens)
                iter_assigned = True

            if not iter_assigned:
                iter_families = _expr_file_family_keys(stmt.iter, var_families)
                _assign_var_families(iter_target_names, iter_families, var_families)
                iter_source_tools = _expr_source_tool_names(stmt.iter, var_source_tools)
                _assign_var_source_tools(iter_target_names, iter_source_tools, var_source_tools)
                iter_provenance_tokens = _expr_provenance_tokens(stmt.iter, var_provenance_tokens)
                _assign_var_provenance_tokens(iter_target_names, iter_provenance_tokens, var_provenance_tokens)
            continue

        if isinstance(stmt, ast.Assign):
            if isinstance(stmt.value, ast.Call):
                call_node = stmt.value
            else:
                inferred_families = _expr_file_family_keys(stmt.value, var_families)
                inferred_source_tools = _expr_source_tool_names(stmt.value, var_source_tools)
                inferred_provenance_tokens = _expr_provenance_tokens(stmt.value, var_provenance_tokens)
                selected_targets = _select_inferred_family_targets(target_names, target_container_names)
                if (
                    not selected_targets
                    and inferred_families
                    and _expr_has_direct_file_signal(stmt.value, var_families)
                ):
                    selected_targets = set(target_names or target_container_names)
                _assign_var_families(
                    selected_targets,
                    inferred_families,
                    var_families,
                )
                _assign_var_source_tools(
                    selected_targets,
                    inferred_source_tools,
                    var_source_tools,
                )
                _assign_var_provenance_tokens(
                    selected_targets,
                    inferred_provenance_tokens,
                    var_provenance_tokens,
                )
                if _expr_has_numeric_signal(stmt.value, numeric_var_names):
                    numeric_var_names.update(target_names)
                continue
        elif isinstance(stmt, ast.AnnAssign):
            if isinstance(stmt.value, ast.Call):
                call_node = stmt.value
            elif stmt.value is not None:
                inferred_families = _expr_file_family_keys(stmt.value, var_families)
                inferred_source_tools = _expr_source_tool_names(stmt.value, var_source_tools)
                inferred_provenance_tokens = _expr_provenance_tokens(stmt.value, var_provenance_tokens)
                selected_targets = _select_inferred_family_targets(target_names, target_container_names)
                if (
                    not selected_targets
                    and inferred_families
                    and _expr_has_direct_file_signal(stmt.value, var_families)
                ):
                    selected_targets = set(target_names or target_container_names)
                _assign_var_families(
                    selected_targets,
                    inferred_families,
                    var_families,
                )
                _assign_var_source_tools(
                    selected_targets,
                    inferred_source_tools,
                    var_source_tools,
                )
                _assign_var_provenance_tokens(
                    selected_targets,
                    inferred_provenance_tokens,
                    var_provenance_tokens,
                )
                if _expr_has_numeric_signal(stmt.value, numeric_var_names):
                    numeric_var_names.update(target_names)
                continue
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call_node = stmt.value
        else:
            continue

        if call_node is None:
            continue

        call_name = _extract_call_name_from_ast(call_node)
        dataflow_tool_name = _extract_dataflow_tool_name(call_node, resolved_known_tool_names)
        input_family_keys, output_family_keys = _split_call_input_output_families(
            call_node,
            target_names,
            var_families,
        )
        input_source_tools: list[str] = []
        if isinstance(call_node.func, ast.Attribute):
            input_source_tools.extend(_expr_source_tool_names(call_node.func.value, var_source_tools))
        for arg in call_node.args:
            input_source_tools.extend(_expr_source_tool_names(arg, var_source_tools))
        for keyword in call_node.keywords:
            if keyword.arg in _GT_DATAFLOW_OUTPUT_ARG_NAMES:
                continue
            input_source_tools.extend(_expr_source_tool_names(keyword.value, var_source_tools))
        input_source_tools = _normalize_tool_name_list(input_source_tools)
        input_provenance_tokens: list[str] = []
        if isinstance(call_node.func, ast.Attribute):
            input_provenance_tokens.extend(_expr_provenance_tokens(call_node.func.value, var_provenance_tokens))
        for arg in call_node.args:
            input_provenance_tokens.extend(_expr_provenance_tokens(arg, var_provenance_tokens))
        for keyword in call_node.keywords:
            if keyword.arg in _GT_DATAFLOW_OUTPUT_ARG_NAMES:
                continue
            input_provenance_tokens.extend(_expr_provenance_tokens(keyword.value, var_provenance_tokens))
        input_provenance_tokens = _normalize_provenance_tokens(input_provenance_tokens)
        referenced_var_names = sorted(_extract_name_ids(call_node))
        has_numeric_inputs = bool(input_family_keys) and _call_has_numeric_non_output_inputs(
            call_node,
            numeric_var_names,
        )
        completion_rule = "dataflow_and_terminal_success" if has_numeric_inputs else "dataflow_only"

        if (
            call_name in {"str", "Path", "PurePath"}
            and target_names
            and input_family_keys
            and all(str(item).startswith("var:") for item in output_family_keys)
        ):
            _assign_var_families(target_names, input_family_keys, var_families)
            _assign_var_source_tools(target_names, input_source_tools, var_source_tools)
            _assign_var_provenance_tokens(target_names, input_provenance_tokens, var_provenance_tokens)
            continue

        if (
            dataflow_tool_name is None
            and target_names
            and any(_looks_like_file_var_name(name) for name in target_names)
            and input_family_keys
            and any(not str(item).startswith("var:") for item in input_family_keys)
            and (
                not output_family_keys
                or all(str(item).startswith("var:") for item in output_family_keys)
            )
        ):
            _assign_var_families(target_names, input_family_keys, var_families)
            _assign_var_source_tools(target_names, input_source_tools, var_source_tools)
            _assign_var_provenance_tokens(target_names, input_provenance_tokens, var_provenance_tokens)
            continue

        if (
            isinstance(call_node.func, ast.Attribute)
            and call_node.func.attr in {"append", "extend", "add"}
        ):
            container_names = _extract_container_names_from_expr(call_node.func.value)
            container_families: list[str] = []
            container_families.extend(input_family_keys)
            container_families.extend(output_family_keys)
            _assign_var_families(container_names, container_families, var_families)
            _assign_var_source_tools(container_names, input_source_tools, var_source_tools)
            _assign_var_provenance_tokens(container_names, input_provenance_tokens, var_provenance_tokens)
            continue

        # Non-tool call (e.g., sorted, os.listdir): propagate input families
        # to target so that downstream code can track file provenance through
        # dictionary operations and variable reassignments.
        if dataflow_tool_name is None and (target_names or target_container_names):
            all_targets = target_names or target_container_names
            _assign_var_families(all_targets, input_family_keys, var_families)
            _assign_var_source_tools(all_targets, input_source_tools, var_source_tools)
            _assign_var_provenance_tokens(all_targets, input_provenance_tokens, var_provenance_tokens)

        output_provenance_tokens: list[str] = []
        if output_family_keys:
            _assign_var_families(target_names or target_container_names, output_family_keys, var_families)
            if dataflow_tool_name:
                output_provenance_token = _build_provenance_token(
                    dataflow_tool_name,
                    input_family_keys=input_family_keys,
                    input_provenance_tokens=input_provenance_tokens,
                )
                if output_provenance_token:
                    output_provenance_tokens = [output_provenance_token]
                _assign_var_source_tools(
                    target_names or target_container_names,
                    [dataflow_tool_name],
                    var_source_tools,
                )
                _assign_var_provenance_tokens(
                    target_names or target_container_names,
                    output_provenance_tokens,
                    var_provenance_tokens,
                )

        if dataflow_tool_name is None:
            continue

        step_input_family_keys = _normalize_step_file_families(input_family_keys)
        step_output_family_keys = _normalize_step_file_families(output_family_keys)

        if step_output_family_keys:
            _append_step(
                "produce",
                dataflow_tool_name,
                target_names=sorted(target_names),
                input_family_keys=step_input_family_keys,
                input_source_tools=input_source_tools,
                input_provenance_tokens=input_provenance_tokens,
                output_family_keys=step_output_family_keys,
                output_provenance_tokens=output_provenance_tokens,
                referenced_var_names=referenced_var_names,
                has_numeric_non_output_inputs=has_numeric_inputs,
                completion_rule=completion_rule,
                requires_terminal_success=has_numeric_inputs,
            )
        elif step_input_family_keys:
            _append_step(
                "consume",
                dataflow_tool_name,
                target_names=sorted(target_names),
                input_family_keys=step_input_family_keys,
                input_source_tools=input_source_tools,
                input_provenance_tokens=input_provenance_tokens,
                output_family_keys=[],
                output_provenance_tokens=[],
                referenced_var_names=referenced_var_names,
                has_numeric_non_output_inputs=has_numeric_inputs,
                completion_rule=completion_rule,
                requires_terminal_success=has_numeric_inputs,
            )

    return _aggregate_gt_dataflow_steps_by_tool(raw_steps)


def _runtime_record_family_keys(
    record: dict[str, Any],
    field_name: str,
    *,
    include_resolved_kwargs_inputs: bool = False,
    include_resolved_kwargs_outputs: bool = False,
) -> list[str]:
    raw_paths = _extract_pathlike_values(record.get(field_name))
    resolved_kwargs = record.get("resolved_kwargs")
    if isinstance(resolved_kwargs, dict):
        for arg_name, value in resolved_kwargs.items():
            is_output_arg = str(arg_name or "") in _GT_DATAFLOW_OUTPUT_ARG_NAMES
            if include_resolved_kwargs_inputs and not is_output_arg:
                raw_paths.extend(_extract_pathlike_values(value))
            if include_resolved_kwargs_outputs and is_output_arg:
                raw_paths.extend(_extract_pathlike_values(value))
    return _ordered_unique(
        _dataflow_family_key(path)
        for path in raw_paths
        if _normalize_pathlike_token(path)
    )


def _tool_names_covered(expected_tool_names, observed_tool_names) -> bool:
    observed = {
        str(item or "").strip().lower()
        for item in observed_tool_names
        if str(item or "").strip()
    }
    if not observed:
        return False
    for expected in expected_tool_names:
        normalized_expected = str(expected or "").strip().lower()
        if normalized_expected and normalized_expected not in observed:
            return False
    return True


def _build_runtime_record_context(
    record: dict[str, Any],
    *,
    produced_path_keys_by_tool: dict[str, set[str]],
    produced_provenance_tokens_by_path_key: dict[str, set[str]],
) -> dict[str, Any] | None:
    tool_name = str(record.get("tool_name") or "").strip()
    status = str(record.get("status") or "").strip().lower()
    if not tool_name or status != "ok":
        return None

    runtime_input_families = _runtime_record_family_keys(
        record,
        "input_paths",
        include_resolved_kwargs_inputs=True,
    )
    input_path_keys = {
        _normalize_family_key(item)
        for item in runtime_input_families
        if _normalize_family_key(item)
    }
    runtime_input_source_tools = [
        producer_tool_name
        for producer_tool_name, produced_path_keys in produced_path_keys_by_tool.items()
        if input_path_keys & produced_path_keys
    ]
    runtime_input_provenance_tokens = _normalize_provenance_tokens(
        token
        for path_key in input_path_keys
        for token in sorted(produced_provenance_tokens_by_path_key.get(path_key, set()))
    )
    runtime_output_families = _ordered_unique(
        _runtime_record_family_keys(
            record,
            "output_arg_paths",
            include_resolved_kwargs_outputs=True,
        )
        + _runtime_record_family_keys(record, "returned_paths")
    )
    runtime_output_provenance_tokens: list[str] = []
    output_provenance_token = _build_provenance_token(
        tool_name,
        input_family_keys=runtime_input_families,
        input_provenance_tokens=runtime_input_provenance_tokens,
    )
    if output_provenance_token:
        runtime_output_provenance_tokens = [output_provenance_token]
    produced_path_keys_by_tool.setdefault(tool_name, set()).update(
        {
            _normalize_family_key(item)
            for item in runtime_output_families
            if _normalize_family_key(item)
        }
    )
    for output_family_key in runtime_output_families:
        normalized_output_family_key = _normalize_family_key(output_family_key)
        if not normalized_output_family_key:
            continue
        produced_provenance_tokens_by_path_key.setdefault(normalized_output_family_key, set()).update(
            runtime_output_provenance_tokens
        )

    return {
        "tool_name": tool_name,
        "runtime_input_family_keys": _ordered_unique(runtime_input_families),
        "runtime_input_source_tools": _normalize_tool_name_list(runtime_input_source_tools),
        "runtime_input_provenance_tokens": runtime_input_provenance_tokens,
        "runtime_output_family_keys": runtime_output_families,
        "runtime_output_provenance_tokens": runtime_output_provenance_tokens,
        "runtime_call_audit": dict(record),
    }


def _merge_runtime_record_context(
    aggregate_ctx: dict[str, Any] | None,
    record_ctx: dict[str, Any],
) -> dict[str, Any]:
    if aggregate_ctx is None:
        return {
            "tool_name": str(record_ctx.get("tool_name") or ""),
            "runtime_input_family_keys": list(record_ctx.get("runtime_input_family_keys") or []),
            "runtime_input_source_tools": list(record_ctx.get("runtime_input_source_tools") or []),
            "runtime_input_provenance_tokens": list(record_ctx.get("runtime_input_provenance_tokens") or []),
            "runtime_output_family_keys": list(record_ctx.get("runtime_output_family_keys") or []),
            "runtime_output_provenance_tokens": list(record_ctx.get("runtime_output_provenance_tokens") or []),
            "runtime_call_audit": [dict(record_ctx.get("runtime_call_audit") or {})],
        }

    aggregate_ctx["runtime_input_family_keys"] = _ordered_unique(
        list(aggregate_ctx.get("runtime_input_family_keys") or [])
        + list(record_ctx.get("runtime_input_family_keys") or [])
    )
    aggregate_ctx["runtime_input_source_tools"] = _normalize_tool_name_list(
        list(aggregate_ctx.get("runtime_input_source_tools") or [])
        + list(record_ctx.get("runtime_input_source_tools") or [])
    )
    aggregate_ctx["runtime_input_provenance_tokens"] = _normalize_provenance_tokens(
        list(aggregate_ctx.get("runtime_input_provenance_tokens") or [])
        + list(record_ctx.get("runtime_input_provenance_tokens") or [])
    )
    aggregate_ctx["runtime_output_family_keys"] = _ordered_unique(
        list(aggregate_ctx.get("runtime_output_family_keys") or [])
        + list(record_ctx.get("runtime_output_family_keys") or [])
    )
    aggregate_ctx["runtime_output_provenance_tokens"] = _normalize_provenance_tokens(
        list(aggregate_ctx.get("runtime_output_provenance_tokens") or [])
        + list(record_ctx.get("runtime_output_provenance_tokens") or [])
    )
    aggregate_ctx["runtime_call_audit"] = list(aggregate_ctx.get("runtime_call_audit") or []) + [
        dict(record_ctx.get("runtime_call_audit") or {})
    ]
    return aggregate_ctx


def _record_matches_step(
    step: dict[str, Any],
    record_ctx: dict[str, Any],
    *,
    terminal_task_success: bool,
    min_output_count: int = 0,
) -> tuple[bool, str | None]:
    expected_input_source_tools = _normalize_tool_name_list(list(step.get("input_source_tools") or []))
    expected_input_provenance_tokens = _normalize_provenance_tokens(list(step.get("input_provenance_tokens") or []))
    strict_expected_input_families = [
        family_key
        for family_key in (step.get("input_family_keys") or [])
        if not str(family_key).startswith("var:")
    ]
    runtime_input_family_keys = list(record_ctx.get("runtime_input_family_keys") or [])

    # Input matching priority: provenance tokens > source tools > family keys.
    # Superset semantics: agent's input files must cover ALL GT-expected patterns.
    if expected_input_provenance_tokens:
        if not _provenance_tokens_covered(
            expected_input_provenance_tokens,
            record_ctx.get("runtime_input_provenance_tokens") or [],
        ):
            return False, "input_provenance_mismatch"
    elif expected_input_source_tools:
        if not _tool_names_covered(
            expected_input_source_tools,
            record_ctx.get("runtime_input_source_tools") or [],
        ):
            return False, "input_source_mismatch"
        # Superset check for consume steps: even if source tools match,
        # verify the specific input files cover GT patterns.
        if strict_expected_input_families:
            if not _family_keys_covered(strict_expected_input_families, runtime_input_family_keys):
                return False, "input_superset_mismatch"
    elif strict_expected_input_families:
        # Superset check for produce steps: agent's inputs must cover GT patterns.
        if not _family_keys_covered(strict_expected_input_families, runtime_input_family_keys):
            return False, "input_superset_mismatch"

    # Output count check.
    expected_output_families = [
        fk for fk in (step.get("output_family_keys") or [])
        if not str(fk).startswith("var:")
    ]
    if expected_output_families and min_output_count > 0:
        runtime_output_count = len(set(record_ctx.get("runtime_output_family_keys") or []))
        if runtime_output_count < min_output_count:
            return False, f"insufficient_output:{runtime_output_count}<{min_output_count}"

    if bool(step.get("requires_terminal_success")) and not terminal_task_success:
        return False, "requires_terminal_success"

    return True, None


def evaluate_gt_dataflow_against_runtime(
    gt_dataflow_steps: list[dict[str, Any]] | None,
    runtime_call_records: list[dict[str, Any]] | None,
    *,
    terminal_task_success: bool,
) -> dict[str, Any]:
    steps = [dict(step) for step in (gt_dataflow_steps or []) if isinstance(step, dict)]
    ordered_step_labels = [str(step.get("label") or "") for step in steps if str(step.get("label") or "").strip()]
    runtime_records = [
        dict(record)
        for record in (runtime_call_records or [])
        if isinstance(record, dict)
        and str(record.get("tool_name") or "").strip()
        and str(record.get("status") or "").strip().lower() == "ok"
    ]

    if not steps:
        return {
            "has_dataflow": False,
            "complete": None,
            "ordered_dataflow_steps": [],
            "completed_dataflow_steps": [],
            "remaining_dataflow_steps": [],
            "progress_ratio": 0.0,
            "completed_count": 0,
            "total_count": 0,
            "out_of_order_calls": [],
            "match_trace": [],
        }

    # --- Tool-based evaluation ---
    # Group steps by tool name.  A tool is "completed" only when ALL its
    # expected input/output file families are covered by the aggregated
    # runtime calls to that tool.

    # 1. Build tool groups from gt_dataflow_steps
    tool_groups: dict[str, dict[str, Any]] = {}  # call_name -> {steps, all_input/output_family_keys, ...}
    tool_order: list[str] = []  # preserve insertion order
    for step in steps:
        call_name = str(step.get("call_name") or "").strip()
        if not call_name:
            continue
        if call_name not in tool_groups:
            tool_groups[call_name] = {
                "call_name": call_name,
                "steps": [],
                "all_input_family_keys": [],
                "all_input_source_tools": [],
                "all_input_provenance_tokens": [],
                "all_output_family_keys": [],
                "all_output_provenance_tokens": [],
                "requires_terminal_success": False,
            }
            tool_order.append(call_name)
        grp = tool_groups[call_name]
        grp["steps"].append(step)
        for fk in (step.get("input_family_keys") or []):
            if fk not in grp["all_input_family_keys"]:
                grp["all_input_family_keys"].append(fk)
        for st in (step.get("input_source_tools") or []):
            if st not in grp["all_input_source_tools"]:
                grp["all_input_source_tools"].append(st)
        for pt in (step.get("input_provenance_tokens") or []):
            if pt not in grp["all_input_provenance_tokens"]:
                grp["all_input_provenance_tokens"].append(pt)
        for fk in (step.get("output_family_keys") or []):
            if fk not in grp["all_output_family_keys"]:
                grp["all_output_family_keys"].append(fk)
        for pt in (step.get("output_provenance_tokens") or []):
            if pt not in grp["all_output_provenance_tokens"]:
                grp["all_output_provenance_tokens"].append(pt)
        if step.get("requires_terminal_success"):
            grp["requires_terminal_success"] = True

    # 2. Build runtime contexts per tool (aggregate all calls to the same tool)
    produced_path_keys_by_tool: dict[str, set[str]] = {}
    produced_provenance_tokens_by_path_key: dict[str, set[str]] = {}
    runtime_ctx_by_tool: dict[str, dict[str, Any]] = {}

    for record in runtime_records:
        record_ctx = _build_runtime_record_context(
            record,
            produced_path_keys_by_tool=produced_path_keys_by_tool,
            produced_provenance_tokens_by_path_key=produced_provenance_tokens_by_path_key,
        )
        if record_ctx is None:
            continue
        tool_name = str(record_ctx.get("tool_name") or "")
        runtime_ctx_by_tool[tool_name] = _merge_runtime_record_context(
            runtime_ctx_by_tool.get(tool_name), record_ctx,
        )

    # 3. Check each tool group for completion
    completed_tools: list[str] = []
    match_trace: list[dict[str, Any]] = []

    for call_name in tool_order:
        grp = tool_groups[call_name]
        runtime_ctx = runtime_ctx_by_tool.get(call_name)

        trace_item: dict[str, Any] = {
            "tool_name": call_name,
            "step_count": len(grp["steps"]),
            "step_labels": [str(s.get("label") or "") for s in grp["steps"]],
        }

        if runtime_ctx is None:
            trace_item["matched"] = False
            trace_item["reason"] = "tool_not_called"
            match_trace.append(trace_item)
            continue

        # Merge expected families from all steps of this tool into a virtual step
        virtual_step: dict[str, Any] = {
            "input_family_keys": grp["all_input_family_keys"],
            "input_source_tools": grp["all_input_source_tools"],
            "input_provenance_tokens": grp["all_input_provenance_tokens"],
            "output_family_keys": grp["all_output_family_keys"],
            "output_provenance_tokens": grp["all_output_provenance_tokens"],
            "requires_terminal_success": grp["requires_terminal_success"],
        }

        # Populate trace with expected vs runtime families
        trace_item["expected_input_family_keys"] = list(grp["all_input_family_keys"])
        trace_item["expected_input_source_tools"] = list(grp["all_input_source_tools"])
        trace_item["expected_input_provenance_tokens"] = list(grp["all_input_provenance_tokens"])
        trace_item["expected_output_family_keys"] = list(grp["all_output_family_keys"])
        trace_item["expected_output_provenance_tokens"] = list(grp["all_output_provenance_tokens"])
        trace_item["runtime_input_family_keys"] = list(runtime_ctx.get("runtime_input_family_keys") or [])
        trace_item["runtime_input_source_tools"] = list(runtime_ctx.get("runtime_input_source_tools") or [])
        trace_item["runtime_input_provenance_tokens"] = list(runtime_ctx.get("runtime_input_provenance_tokens") or [])
        trace_item["runtime_output_family_keys"] = list(runtime_ctx.get("runtime_output_family_keys") or [])
        trace_item["runtime_output_provenance_tokens"] = list(runtime_ctx.get("runtime_output_provenance_tokens") or [])
        trace_item["runtime_output_count"] = len(runtime_ctx.get("runtime_output_family_keys") or [])
        trace_item["runtime_call_count"] = len(runtime_ctx.get("runtime_call_audit") or [])

        matched, reason = _record_matches_step(
            virtual_step,
            runtime_ctx,
            terminal_task_success=terminal_task_success,
            min_output_count=len(grp["steps"]),
        )
        trace_item["matched"] = matched
        trace_item["reason"] = "matched" if matched else reason
        match_trace.append(trace_item)

        if matched:
            completed_tools.append(call_name)

    total_tools = len(tool_order)
    completed_count = len(completed_tools)
    progress_ratio = (completed_count / total_tools) if total_tools > 0 else 0.0

    # Preserve backward-compatible step-level labels for remaining/completed lists
    completed_step_labels: list[str] = []
    for call_name in completed_tools:
        for step in tool_groups[call_name]["steps"]:
            lbl = str(step.get("label") or call_name)
            completed_step_labels.append(lbl)

    remaining_step_labels = [lbl for lbl in ordered_step_labels if lbl not in set(completed_step_labels)]

    return {
        "has_dataflow": True,
        "complete": completed_count >= total_tools,
        "ordered_dataflow_steps": steps,
        "completed_dataflow_steps": completed_step_labels,
        "remaining_dataflow_steps": remaining_step_labels,
        "progress_ratio": progress_ratio,
        "completed_count": completed_count,
        "total_count": total_tools,
        "out_of_order_calls": [],
        "match_trace": match_trace,
    }


def compute_gt_dataflow_progress_annotations_by_turn(
    gt_dataflow_steps: list[dict[str, Any]] | None,
    turn_runtime_call_records: dict[int, list[dict[str, Any]]] | None,
    *,
    terminal_task_success: bool,
    progress_budget: float = 0.0,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    steps = [dict(step) for step in (gt_dataflow_steps or []) if isinstance(step, dict)]
    sorted_turns = sorted(
        int(turn_num)
        for turn_num in (turn_runtime_call_records or {}).keys()
    )
    ordered_step_labels = [str(step.get("label") or "") for step in steps if str(step.get("label") or "").strip()]
    annotations: dict[int, dict[str, Any]] = {
        turn_num: {
            "bonus": 0.0,
            "events": [],
            "progress_ratio_before": 0.0,
            "progress_ratio_after": 0.0,
            "completed_plan_tools_after": [],
            "remaining_plan_tools_after": list(ordered_step_labels),
            "out_of_order_calls": [],
        }
        for turn_num in sorted_turns
    }

    # Build tool groups from gt_dataflow_steps (same logic as evaluate_gt_dataflow_against_runtime)
    tool_groups: dict[str, dict[str, Any]] = {}
    tool_order: list[str] = []
    for step in steps:
        call_name = str(step.get("call_name") or "").strip()
        if not call_name:
            continue
        if call_name not in tool_groups:
            tool_groups[call_name] = {
                "call_name": call_name,
                "steps": [],
                "all_input_family_keys": [],
                "all_input_source_tools": [],
                "all_input_provenance_tokens": [],
                "all_output_family_keys": [],
                "all_output_provenance_tokens": [],
                "requires_terminal_success": False,
            }
            tool_order.append(call_name)
        grp = tool_groups[call_name]
        grp["steps"].append(step)
        for fk in (step.get("input_family_keys") or []):
            if fk not in grp["all_input_family_keys"]:
                grp["all_input_family_keys"].append(fk)
        for st in (step.get("input_source_tools") or []):
            if st not in grp["all_input_source_tools"]:
                grp["all_input_source_tools"].append(st)
        for pt in (step.get("input_provenance_tokens") or []):
            if pt not in grp["all_input_provenance_tokens"]:
                grp["all_input_provenance_tokens"].append(pt)
        for fk in (step.get("output_family_keys") or []):
            if fk not in grp["all_output_family_keys"]:
                grp["all_output_family_keys"].append(fk)
        for pt in (step.get("output_provenance_tokens") or []):
            if pt not in grp["all_output_provenance_tokens"]:
                grp["all_output_provenance_tokens"].append(pt)
        if step.get("requires_terminal_success"):
            grp["requires_terminal_success"] = True

    total_tools = len(tool_order)
    if total_tools == 0:
        return annotations, {
            "progress_mode": "gt_dataflow",
            "ordered_plan_tools": list(ordered_step_labels),
            "completed_plan_tools": [],
            "remaining_plan_tools": list(ordered_step_labels),
            "ordered_dataflow_steps": steps,
            "completed_dataflow_steps": [],
            "remaining_dataflow_steps": list(ordered_step_labels),
            "progress_ratio": 0.0,
            "completed_count": 0,
            "total_count": 0,
            "progress_budget": float(progress_budget),
            "out_of_order_calls": [],
            "pending_candidates": [],
        }

    per_tool_bonus = float(progress_budget) / float(total_tools) if float(progress_budget) > 0.0 else 0.0

    # Track runtime contexts per tool across all turns
    produced_path_keys_by_tool: dict[str, set[str]] = {}
    produced_provenance_tokens_by_path_key: dict[str, set[str]] = {}
    runtime_ctx_by_tool: dict[str, dict[str, Any]] = {}
    completed_tools: list[str] = []

    for turn_num in sorted_turns:
        ann = annotations[turn_num]
        completed_before = len(completed_tools)
        ann["progress_ratio_before"] = completed_before / total_tools

        for record in (turn_runtime_call_records or {}).get(turn_num, []):
            record_ctx = _build_runtime_record_context(
                record,
                produced_path_keys_by_tool=produced_path_keys_by_tool,
                produced_provenance_tokens_by_path_key=produced_provenance_tokens_by_path_key,
            )
            if record_ctx is None:
                continue
            tool_name = str(record_ctx.get("tool_name") or "")
            runtime_ctx_by_tool[tool_name] = _merge_runtime_record_context(
                runtime_ctx_by_tool.get(tool_name), record_ctx,
            )

        # After processing all records for this turn, check if any new tools are completed
        for call_name in tool_order:
            if call_name in completed_tools:
                continue
            grp = tool_groups[call_name]
            runtime_ctx = runtime_ctx_by_tool.get(call_name)
            if runtime_ctx is None:
                continue

            virtual_step: dict[str, Any] = {
                "input_family_keys": grp["all_input_family_keys"],
                "input_source_tools": grp["all_input_source_tools"],
                "input_provenance_tokens": grp["all_input_provenance_tokens"],
                "output_family_keys": grp["all_output_family_keys"],
                "output_provenance_tokens": grp["all_output_provenance_tokens"],
                "requires_terminal_success": grp["requires_terminal_success"],
            }
            matched, reason = _record_matches_step(
                virtual_step,
                runtime_ctx,
                terminal_task_success=terminal_task_success,
                min_output_count=len(grp["steps"]),
            )
            if matched:
                completed_tools.append(call_name)
                ann["bonus"] += per_tool_bonus
                step_labels = [str(s.get("label") or call_name) for s in grp["steps"]]
                for lbl in step_labels:
                    ann["events"].append(f"dataflow_reward:{lbl}")
            else:
                ann["events"].append(f"dataflow_tool_incomplete:{call_name}:{reason}")

        completed_after = len(completed_tools)
        ann["progress_ratio_after"] = completed_after / total_tools
        ann["completed_plan_tools_after"] = list(completed_tools)
        ann["remaining_plan_tools_after"] = [c for c in tool_order if c not in set(completed_tools)]

    # Build backward-compatible completed step labels
    completed_step_labels: list[str] = []
    for call_name in completed_tools:
        for step in tool_groups[call_name]["steps"]:
            completed_step_labels.append(str(step.get("label") or call_name))

    remaining_step_labels = [lbl for lbl in ordered_step_labels if lbl not in set(completed_step_labels)]

    return annotations, {
        "progress_mode": "gt_dataflow",
        "ordered_plan_tools": list(ordered_step_labels),
        "completed_plan_tools": list(completed_tools),
        "remaining_plan_tools": [c for c in tool_order if c not in set(completed_tools)],
        "ordered_dataflow_steps": steps,
        "completed_dataflow_steps": completed_step_labels,
        "remaining_dataflow_steps": remaining_step_labels,
        "progress_ratio": (len(completed_tools) / total_tools) if total_tools > 0 else 0.0,
        "completed_count": len(completed_tools),
        "total_count": total_tools,
        "progress_budget": float(progress_budget),
        "out_of_order_calls": [],
        "pending_candidates": [],
    }
