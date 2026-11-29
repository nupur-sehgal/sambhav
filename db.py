import json
import os

from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")

# Fields that must never reach the LLM or the UI.
EXCLUDED_FIELDS = {"embedding"}

# System databases we never expose.
SKIP_DBS = {"admin", "local", "config", "college_db"}

_client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=10000)


def ping() -> bool:
    _client.admin.command("ping")
    return True


# --------------------------------------------------
# Listing what exists
# --------------------------------------------------

def list_targets() -> list[tuple[str, str]]:
    """Every (db_name, collection_name) pair in the server."""
    targets = []
    for db_name in _client.list_database_names():
        if db_name in SKIP_DBS:
            continue
        for coll_name in _client[db_name].list_collection_names():
            targets.append((db_name, coll_name))
    return targets


def get_collection(db_name: str, coll_name: str):
    """Safe accessor: only allows db/collections that really exist."""
    if (db_name, coll_name) not in set(list_targets()):
        raise ValueError(f"Unknown collection: {db_name}.{coll_name}")
    return _client[db_name][coll_name]


# --------------------------------------------------
# Schema description (now per collection)
# --------------------------------------------------

_schema_cache: dict[tuple[str, str], dict] = {}


def _flatten(doc: dict, prefix: str = ""):
    for key, value in doc.items():
        if key in EXCLUDED_FIELDS:
            continue
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            yield from _flatten(value, f"{path}.")
        else:
            yield path, value


def _type_name(value) -> str:
    if isinstance(value, list) and value:
        return f"list[{type(value[0]).__name__}]"
    return type(value).__name__


def get_collection_schema_dict(db_name: str, coll_name: str,
                               sample_size: int = 50,
                               refresh: bool = False) -> dict:
    key = (db_name, coll_name)
    if key in _schema_cache and not refresh:
        return _schema_cache[key]

    coll = _client[db_name][coll_name]
    samples = list(
        coll.aggregate([
            {"$sample": {"size": sample_size}},
            {"$project": {field: 0 for field in EXCLUDED_FIELDS}},
        ])
    )

    types: dict[str, set[str]] = {}
    values: dict[str, list[str]] = {}

    for doc in samples:
        for path, value in _flatten(doc):
            if path == "_id":
                continue
            types.setdefault(path, set()).add(_type_name(value))
            if isinstance(value, (str, int, float, bool)):
                text = str(value)[:40]
                seen = values.setdefault(path, [])
                if len(seen) < 25 and text not in seen:
                    seen.append(text)

    schema = {}
    for path, type_set in sorted(types.items()):
        entry = {"types": sorted(type_set)}
        if path in values:
            vals = values[path]
            # Short fixed lists (like status) are shown in full; others get 3.
            entry["examples"] = vals if len(vals) <= 8 else vals[:3]
            entry["values"] = vals  # used only for retrieval
        schema[path] = entry

    if schema:
        _schema_cache[key] = schema
    return schema


def get_collection_schema(db_name: str, coll_name: str) -> str:
    schema = get_collection_schema_dict(db_name, coll_name)
    if not schema:
        return f"{db_name}.{coll_name} is empty."
    prompt_schema = {
        field: {k: v for k, v in info.items() if k != "values"}
        for field, info in schema.items()
    }
    return json.dumps(prompt_schema, indent=2, default=str)


# --------------------------------------------------
# One-line description used for retrieval (embedding)
# --------------------------------------------------

def describe_collection(db_name: str, coll_name: str) -> str:
    schema = get_collection_schema_dict(db_name, coll_name)
    parts = []
    for field, info in schema.items():
        examples = info.get("examples")
        if examples:
            parts.append(f"{field} (e.g. {', '.join(examples[:2])})")
        else:
            parts.append(field)
    text = f"Database {db_name}, collection {coll_name}. Fields: {', '.join(parts)}"
    return text[:2000]  # keep each description a reasonable size