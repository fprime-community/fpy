"""
Dictionary parser for FPP JSON dictionaries.

Replaces the fprime-gds JSON loaders with a single unified parser that reads
the JSON dictionary and produces FpyType / CmdDef / ChDef / PrmDef objects.
"""

from __future__ import annotations

import json
from functools import lru_cache

from fpy.types import (
    FpyType,
    FpyValue,
    TypeKind,
    StructMember,
    CmdDef,
    ChDef,
    PrmDef,
    PRIMITIVE_TYPE_MAP,
    F32,
    F64,
    BOOL,
)

# Map of representation type name -> expected by enum rep_type
ENUM_REP_TYPES = {"U8", "U16", "U32", "U64", "I8", "I16", "I32", "I64"}


def json_default_to_fpy_value(raw: object, typ: FpyType) -> FpyValue:
    """Convert a raw JSON default value into an FpyValue for the given type.

    Handles primitives (int, float, bool, str), enums (qualified constant name),
    arrays (list of element defaults), and structs (dict of member defaults).
    """
    kind = typ.kind

    if kind == TypeKind.BOOL:
        assert isinstance(raw, bool), f"Expected bool default, got {type(raw)}"
        return FpyValue(typ, raw)

    if kind in (
        TypeKind.U8,
        TypeKind.U16,
        TypeKind.U32,
        TypeKind.U64,
        TypeKind.I8,
        TypeKind.I16,
        TypeKind.I32,
        TypeKind.I64,
    ):
        assert isinstance(raw, int), f"Expected int default, got {type(raw)}"
        return FpyValue(typ, raw)

    if kind in (TypeKind.F32, TypeKind.F64):
        assert isinstance(raw, (int, float)), f"Expected float default, got {type(raw)}"
        return FpyValue(typ, float(raw))

    if kind in (TypeKind.STRING, TypeKind.INTERNAL_STRING):
        assert isinstance(raw, str), f"Expected str default, got {type(raw)}"
        return FpyValue(typ, raw)

    if kind == TypeKind.ENUM:
        assert isinstance(raw, str), f"Expected str default for enum, got {type(raw)}"
        # raw is a qualified name like "Ref.Choice.ONE" or "Choice.ONE"
        # Extract just the constant name (last dotted component)
        const_name = raw.rsplit(".", 1)[-1]
        assert (
            const_name in typ.enum_dict
        ), f"Unknown enum constant '{const_name}' for {typ.name}"
        return FpyValue(typ, const_name)

    if kind == TypeKind.ARRAY:
        assert isinstance(
            raw, list
        ), f"Expected list default for array, got {type(raw)}"
        assert (
            len(raw) == typ.length
        ), f"Array default length {len(raw)} != expected {typ.length}"
        elements = [json_default_to_fpy_value(elem, typ.elem_type) for elem in raw]
        return FpyValue(typ, elements)

    if kind == TypeKind.STRUCT:
        assert isinstance(
            raw, dict
        ), f"Expected dict default for struct, got {type(raw)}"
        members_dict = {}
        for m in typ.members:
            assert (
                m.name in raw
            ), f"Struct default missing member '{m.name}' for {typ.name}"
            members_dict[m.name] = json_default_to_fpy_value(raw[m.name], m.type)
        return FpyValue(typ, members_dict)

    assert False, f"Cannot convert default for type {typ}"


def _resolve_type(type_desc: dict, type_defs: dict[str, FpyType]) -> FpyType:
    """Resolve a Type Descriptor JSON object to an FpyType.

    Args:
        type_desc: A Type Descriptor dict with at least 'kind' and 'name'.
        type_defs: Already-parsed type definitions, keyed by qualifiedName.

    Returns:
        An FpyType instance.
    """
    kind = type_desc["kind"]
    name = type_desc["name"]

    if kind == "integer":
        assert name in PRIMITIVE_TYPE_MAP, f"Unknown integer type: {name}"
        return PRIMITIVE_TYPE_MAP[name]

    if kind == "float":
        if type_desc["size"] == 32:
            return F32
        elif type_desc["size"] == 64:
            return F64
        else:
            assert False, f"Unknown float size: {type_desc['size']}"

    if kind == "bool":
        return BOOL

    if kind == "string":
        max_length = type_desc.get("size")
        return FpyType(TypeKind.STRING, f"String_{max_length}", max_length=max_length)

    if kind == "qualifiedIdentifier":
        assert name in type_defs, f"Unknown type reference: {name}"
        return type_defs[name]

    assert False, f"Unknown type kind: {kind}"


def _parse_type_definitions(raw_type_defs: list[dict]) -> dict[str, FpyType]:
    """Parse all type definitions from the dictionary.

    Type definitions can reference each other via qualifiedIdentifier,
    so we do multiple passes until all are resolved.

    Returns:
        dict mapping qualifiedName -> FpyType
    """
    type_defs: dict[str, FpyType] = {}

    # Separate by kind for ordered processing
    aliases = []
    enums = []
    arrays = []
    structs = []

    for td in raw_type_defs:
        kind = td["kind"]
        if kind == "alias":
            aliases.append(td)
        elif kind == "enum":
            enums.append(td)
        elif kind == "array":
            arrays.append(td)
        elif kind == "struct":
            structs.append(td)
        else:
            assert False, f"Unknown type definition kind: {kind}"

    # Phase 1: Parse enums (they only reference primitive types)
    for td in enums:
        name = td["qualifiedName"]
        rep_type_desc = td["representationType"]
        rep_type_name = rep_type_desc["name"]
        assert (
            rep_type_name in ENUM_REP_TYPES
        ), f"Enum {name} has unsupported representation type: {rep_type_name}"
        enum_dict = {}
        for const in td["enumeratedConstants"]:
            enum_dict[const["name"]] = const["value"]
        default = td["default"]
        type_defs[name] = FpyType(
            TypeKind.ENUM,
            name,
            enum_dict=enum_dict,
            rep_type=PRIMITIVE_TYPE_MAP[rep_type_name],
            json_default=default,
        )

    # Phase 2: Parse arrays, aliases, and structs (may all reference each other)
    # Arrays can reference structs/aliases (e.g., array of ThrusterCommand)
    # Aliases can reference arrays (e.g., type U256 = U64x4)
    # Structs can reference arrays/aliases (e.g., member: U256)
    # So we need to iteratively resolve all three together
    remaining = (
        [("array", td) for td in arrays]
        + [("alias", td) for td in aliases]
        + [("struct", td) for td in structs]
    )
    max_iterations = len(remaining) + 1
    for _ in range(max_iterations):
        still_remaining = []
        for kind, td in remaining:
            name = td["qualifiedName"]
            try:
                if kind == "array":
                    elem_type = _resolve_type(td["elementType"], type_defs)
                    length = td["size"]
                    default = td["default"]
                    type_defs[name] = FpyType(
                        TypeKind.ARRAY,
                        name,
                        elem_type=elem_type,
                        length=length,
                        json_default=default,
                    )
                elif kind == "alias":
                    underlying = td["underlyingType"]
                    resolved = _resolve_type(underlying, type_defs)
                    type_defs[name] = resolved
                else:  # struct
                    members_json = td["members"]
                    sorted_members = sorted(
                        members_json.items(), key=lambda kv: kv[1]["index"]
                    )
                    member_list = []
                    for member_name, member_desc in sorted_members:
                        member_type = _resolve_type(member_desc["type"], type_defs)
                        # Handle struct member arrays (member has "size" key)
                        if "size" in member_desc:
                            array_size = member_desc["size"]
                            array_name = f"Array_{member_type.name}_{array_size}"
                            # Check if we already have this array type
                            if array_name not in type_defs:
                                type_defs[array_name] = FpyType(
                                    TypeKind.ARRAY,
                                    array_name,
                                    elem_type=member_type,
                                    length=array_size,
                                )
                            member_type = type_defs[array_name]
                        member_list.append(StructMember(member_name, member_type))
                    default = td["default"]
                    type_defs[name] = FpyType(
                        TypeKind.STRUCT,
                        name,
                        members=tuple(member_list),
                        json_default=default,
                    )
            except (AssertionError, KeyError):
                still_remaining.append((kind, td))
        if not still_remaining:
            break
        remaining = still_remaining
    else:
        unresolved = [td["qualifiedName"] for _, td in remaining]
        assert False, f"Could not resolve types: {unresolved}"

    return type_defs


def _parse_commands(
    raw_commands: list[dict], type_defs: dict[str, FpyType]
) -> tuple[dict[int, CmdDef], dict[str, CmdDef]]:
    """Parse command definitions from the dictionary.

    Returns:
        Tuple of (id_dict, name_dict) where:
        - id_dict maps opcode (int) -> CmdDef
        - name_dict maps qualified name (str) -> CmdDef
    """
    id_dict: dict[int, CmdDef] = {}
    name_dict: dict[str, CmdDef] = {}

    for cmd_json in raw_commands:
        full_name = cmd_json["name"]
        opcode = cmd_json["opcode"]

        arguments = []
        for param in cmd_json.get("formalParams", []):
            param_name = param["name"]
            param_desc = param.get("annotation", "")
            param_type = _resolve_type(param["type"], type_defs)
            arguments.append((param_name, param_desc, param_type))

        description = cmd_json.get("annotation", "")

        cmd = CmdDef(full_name, opcode, arguments, description)
        id_dict[opcode] = cmd
        name_dict[full_name] = cmd

    return id_dict, name_dict


def _parse_channels(
    raw_channels: list[dict], type_defs: dict[str, FpyType]
) -> tuple[dict[int, ChDef], dict[str, ChDef]]:
    """Parse telemetry channel definitions from the dictionary.

    Returns:
        Tuple of (id_dict, name_dict).
    """
    id_dict: dict[int, ChDef] = {}
    name_dict: dict[str, ChDef] = {}

    for ch_json in raw_channels:
        full_name = ch_json["name"]
        ch_id = ch_json["id"]
        ch_type = _resolve_type(ch_json["type"], type_defs)
        description = ch_json.get("annotation", "")

        ch = ChDef(full_name, ch_id, ch_type, description)
        id_dict[ch_id] = ch
        name_dict[full_name] = ch

    return id_dict, name_dict


def _parse_parameters(
    raw_params: list[dict], type_defs: dict[str, FpyType]
) -> tuple[dict[int, PrmDef], dict[str, PrmDef]]:
    """Parse parameter definitions from the dictionary.

    Returns:
        Tuple of (id_dict, name_dict).
    """
    id_dict: dict[int, PrmDef] = {}
    name_dict: dict[str, PrmDef] = {}

    for prm_json in raw_params:
        full_name = prm_json["name"]
        prm_id = prm_json["id"]
        prm_type = _resolve_type(prm_json["type"], type_defs)
        default_val = prm_json.get("default")

        prm = PrmDef(full_name, prm_id, prm_type, default_val)
        id_dict[prm_id] = prm
        name_dict[full_name] = prm

    return id_dict, name_dict


def _parse_constants(
    raw_constants: list[dict], type_defs: dict[str, FpyType]
) -> dict[str, FpyValue]:
    """Parse constants from the dictionary.

    Resolves the type descriptor for each constant if present and converts the raw JSON
    value into an ``FpyValue``.

    Returns:
        dict mapping qualifiedName -> FpyValue.
    """
    constants: dict[str, FpyValue] = {}
    for const in raw_constants:
        name = const["qualifiedName"]
        value = const["value"]
        type_desc = const.get("type")
        typ = _resolve_type(type_desc, type_defs)
        constants[name] = json_default_to_fpy_value(value, typ)
    return constants


def _parse_identifiers(raw_entries: list[dict]) -> dict[str, int]:
    """Parse the identifier of each event, record or container.

    Returns:
        dict mapping qualified name -> identifier.
    """
    return {entry["name"]: entry["id"] for entry in raw_entries}


def _parse_packet_identifiers(raw_packet_sets: list[dict]) -> dict[str, int]:
    """Parse the identifier of each telemetry packet.

    Returns:
        dict mapping "<packet set name>.<packet name>" -> identifier.
    """
    identifiers: dict[str, int] = {}
    for packet_set in raw_packet_sets:
        for packet in packet_set["members"]:
            identifiers[f"{packet_set['name']}.{packet['name']}"] = packet["id"]
    return identifiers


@lru_cache(maxsize=4)
def load_dictionary(dictionary_path: str) -> dict:
    """Load and parse a complete FPP JSON dictionary.

    Returns a dict with keys:
        - 'type_defs': dict[str, FpyType] — all type definitions by qualifiedName
        - 'cmd_id_dict': dict[int, CmdDef] — commands by opcode
        - 'cmd_name_dict': dict[str, CmdDef] — commands by qualified name
        - 'ch_id_dict': dict[int, ChDef] — channels by ID
        - 'ch_name_dict': dict[str, ChDef] — channels by qualified name
        - 'prm_id_dict': dict[int, PrmDef] — parameters by ID
        - 'prm_name_dict': dict[str, PrmDef] — parameters by qualified name
        - 'constants': dict[str, object] — constants by qualifiedName
        - 'event_ids': dict[str, int] — event identifiers by qualified name
        - 'record_ids': dict[str, int] — record identifiers by qualified name
        - 'container_ids': dict[str, int] — container identifiers by qualified name
        - 'packet_ids': dict[str, int] — telemetry packet identifiers by
          "<packet set name>.<packet name>"
        - 'metadata': dict — raw metadata
    """
    with open(dictionary_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    type_defs = _parse_type_definitions(raw.get("typeDefinitions", []))
    cmd_id_dict, cmd_name_dict = _parse_commands(raw.get("commands", []), type_defs)
    ch_id_dict, ch_name_dict = _parse_channels(
        raw.get("telemetryChannels", []), type_defs
    )
    prm_id_dict, prm_name_dict = _parse_parameters(raw.get("parameters", []), type_defs)
    constants = _parse_constants(raw.get("constants", []), type_defs)

    return {
        "type_defs": type_defs,
        "cmd_id_dict": cmd_id_dict,
        "cmd_name_dict": cmd_name_dict,
        "ch_id_dict": ch_id_dict,
        "ch_name_dict": ch_name_dict,
        "prm_id_dict": prm_id_dict,
        "prm_name_dict": prm_name_dict,
        "constants": constants,
        "event_ids": _parse_identifiers(raw.get("events", [])),
        "record_ids": _parse_identifiers(raw.get("records", [])),
        "container_ids": _parse_identifiers(raw.get("containers", [])),
        "packet_ids": _parse_packet_identifiers(raw.get("telemetryPacketSets", [])),
        "metadata": raw.get("metadata", {}),
    }
