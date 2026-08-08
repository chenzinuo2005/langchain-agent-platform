import json
from typing import Any
from urllib.parse import quote, urljoin

import httpx
import yaml
from langchain_core.tools import BaseTool, StructuredTool

HTTP_METHODS = ("get", "post", "put", "patch", "delete")


def _deref(schema: Any, spec: dict) -> Any:
    if isinstance(schema, dict):
        if "$ref" in schema:
            ref = schema["$ref"].lstrip("#/").split("/")
            node: Any = spec
            for part in ref:
                node = node[part]
            return _deref(node, spec)
        return {k: _deref(v, spec) for k, v in schema.items()}
    if isinstance(schema, list):
        return [_deref(v, spec) for v in schema]
    return schema


def load_spec(source: str | dict) -> dict:
    """URL / 文件路径 / dict / JSON 或 YAML 字符串 → spec dict"""
    if isinstance(source, dict):
        return source
    if source.lstrip().startswith(("{", "openapi:", "swagger:")):
        return yaml.safe_load(source)
    if "://" in source:
        text = httpx.get(source, timeout=30).text
    else:
        with open(source, encoding="utf-8") as f:
            text = f.read()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return yaml.safe_load(text)


def openapi_spec_to_tools(
    spec: dict, headers: dict | None = None, source_url: str | None = None
) -> list[BaseTool]:
    server = (spec.get("servers") or [{"url": "/"}])[0]["url"].rstrip("/")
    if not server.startswith(("http://", "https://")) and source_url and "://" in source_url:
        server = urljoin(source_url, server).rstrip("/")
    base_url = server
    tools: list[BaseTool] = []

    for path, path_item in (spec.get("paths") or {}).items():
        for method in HTTP_METHODS:
            op = path_item.get(method)
            if op is None:
                continue
            operation_id = op.get("operationId") or f"{method}_{path}"
            name = operation_id.replace("-", "_").replace(".", "_")
            summary = op.get("summary") or op.get("description") or operation_id

            properties: dict[str, Any] = {}
            required: list[str] = []
            for p in op.get("parameters", []):
                p = _deref(p, spec)
                if p.get("in") in ("query", "path") and p.get("schema"):
                    properties[p["name"]] = _deref(p["schema"], spec)
                    if p.get("required"):
                        required.append(p["name"])
            if op.get("requestBody"):
                content = op["requestBody"].get("content", {})
                schema = (content.get("application/json") or {}).get("schema")
                if schema:
                    properties["body"] = _deref(schema, spec)
                    if op["requestBody"].get("required"):
                        required.append("body")

            args_schema = (
                {"type": "object", "properties": properties, "required": required}
                if properties
                else {"type": "object", "properties": {}}
            )

            def _make(m: str, p: str, desc: str):
                def run(**kwargs: Any) -> str:
                    url = base_url + p
                    params: dict[str, Any] = {}
                    for k, v in kwargs.items():
                        if k == "body":
                            continue
                        placeholder = "{" + k + "}"
                        if placeholder in p:
                            url = url.replace(placeholder, quote(str(v), safe=""))
                        else:
                            params[k] = v
                    client = httpx.Client(headers=headers or {}, timeout=30.0)
                    try:
                        resp = client.request(
                            m.upper(), url, params=params or None, json=kwargs.get("body")
                        )
                        resp.raise_for_status()
                        return resp.text
                    finally:
                        client.close()
                return run

            tools.append(
                StructuredTool.from_function(
                    func=_make(method, path, summary),
                    name=name,
                    description=summary,
                    args_schema=args_schema,
                    handle_tool_error=True,
                )
            )
    return tools