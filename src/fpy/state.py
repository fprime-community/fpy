from __future__ import annotations
from functools import lru_cache
from typing import Iterable, Union
from dataclasses import dataclass, field

import fpy.types
from fpy.dictionary import json_default_to_fpy_value, load_dictionary
from fpy.error import CompileError, CompileWarning, DictionaryError, WarningType
from fpy.macros import MACROS, TIME_MACRO
from fpy.symbols import (
    BUILTIN_MODULE_NAMES,
    CallableSymbol,
    CastSymbol,
    CommandSymbol,
    NameGroup,
    Scope,
    Symbol,
    SymbolTable,
    TypeCtorSymbol,
    UnusableName,
    VariableSymbol,
    create_symbol_table,
    merge_builtin_modules,
    merge_symbol_tables,
)
from fpy.syntax import (
    Ast,
    AstBreak,
    AstContinue,
    AstDef,
    AstExpr,
    AstFor,
    AstFuncCall,
    AstIdent,
    AstOp,
    AstReference,
    AstReturn,
    AstBlock,
    AstWhile,
)
from fpy.types import (
    BLOCK_STATE,
    OpCase,
    BOOL,
    CHECK_STATE,
    CMD_RESPONSE,
    DEFAULT_FW_SERIALIZE_FALSE_VALUE,
    DEFAULT_FW_SERIALIZE_TRUE_VALUE,
    DEFAULT_MAX_DIRECTIVES_COUNT,
    DEFAULT_MAX_DIRECTIVE_SIZE,
    DEFAULT_MAX_SEQ_ARG_COUNT,
    DEFAULT_MAX_STACK_SIZE,
    DEFAULT_SEQ_ARGS_BUFFER_SIZE,
    DEFAULT_TIME_BASE,
    FLAGS_TYPE,
    I64,
    LOG_SEVERITY,
    SEQ_ARGS,
    PARAM_VALID,
    SPECIFIC_NUMERIC_TYPES,
    TIME,
    TIME_BASE,
    TIME_COMPARISON,
    TIME_INTERVAL,
    TLM_VALID,
    U16,
    U32,
    FpyType,
    FpyValue,
    TypeKind,
)
from fpy.bytecode.directives import update_configurable_types_from_dict


class BackendState:
    """Base for what a backend works out about a program while lowering it.
    Each backend defines its own subclass and installs it on
    CompileState.backend."""


@dataclass
class ForLoopAnalysis:
    loop_var: VariableSymbol
    upper_bound_var: VariableSymbol


@dataclass
class CompileState:
    """a collection of input, internal and output state variables and maps"""

    main_scope: Scope = None
    """The main sequence's scope: a child of `base_scope` holding the main
    sequence's own top-level definitions. None until CreateScopes runs"""

    type_defs: dict = field(default_factory=dict)
    """Flat map of fully-qualified type name to FpyType, for resolving types at compile time."""
    seq_maps: list[tuple[str, str]] = field(default_factory=list)
    """Ordered (bin_prefix, fpy_prefix) pairs (--seq-map): how a sequence-run
    command's onboard binary path is mapped to the target's .fpy source file."""
    # Sequence limits loaded from dictionary (or defaults if not specified)
    max_directives_count: int = DEFAULT_MAX_DIRECTIVES_COUNT
    max_directive_size: int = DEFAULT_MAX_DIRECTIVE_SIZE
    max_seq_arg_count: int = DEFAULT_MAX_SEQ_ARG_COUNT
    max_stack_size: int = DEFAULT_MAX_STACK_SIZE
    # Command transport limits loaded from dictionary. None means the constant
    # is not in the dictionary, in which case the corresponding check is skipped.
    com_buffer_max_size: int | None = None
    cmd_arg_buffer_max_size: int | None = None
    cmd_names_by_opcode: dict[int, str] = field(default_factory=dict)
    """Map of command opcode to fully-qualified command name, for error messages."""

    next_node_id: int = 0
    root_block: AstBlock = None
    """the outermost block: the library root, which owns the base scope and holds
    the builtin library functions, the main block, and every imported sequence
    block as its children. Built by _build_root_block."""
    main_block: AstBlock = None
    """the main sequence's block (the executable body), a child of `root`. The
    frame layout and directive stream are generated from this block, not `root`
    (which also contains the builtin library and the imported sequences)."""
    imported_blocks: list = field(default_factory=list, repr=False)
    """every imported sequence file's block B, collected by ConstructAst.
    _build_root_block installs them as children of the library `root`
    (siblings of `main_block`), making each "a sibling of the main sequence's
    block": an isolated scope block that does not execute inline."""
    parent_map: dict[Ast, Ast] = field(default_factory=dict, repr=False)
    """map of each node to its parent node in the AST"""
    enclosing_scope: dict[Ast, Scope] = field(default_factory=dict, repr=False)
    """map of node to its enclosing Scope (block scope, function scope, a
    sequence's root scope, or the base scope)."""
    for_loops: dict[AstFor, ForLoopAnalysis] = field(default_factory=dict)
    """map of for loops to a ForLoopAnalysis struct, which contains additional info about the loops"""
    enclosing_loops: dict[Union[AstBreak, AstContinue], Union[AstFor, AstWhile]] = (
        field(default_factory=dict)
    )
    """map of break/continue to the loop which contains the break/continue"""
    desugared_for_loops: dict[AstWhile, AstFor] = field(default_factory=dict)
    """mapping of while loops which are desugared for loops, to the original node from which they came"""

    enclosing_funcs: dict[AstReturn, AstDef] = field(default_factory=dict)

    contextual_name_group: dict[AstExpr, NameGroup] = field(
        default_factory=dict, repr=False
    )
    """The name group an expression is used in, determined purely from where it
    appears (a func's callee is CALLABLE, a type annotation is TYPE, an
    operand/argument/rhs is VALUE)."""

    resolved_symbols: dict[AstReference, Symbol] = field(
        default_factory=dict, repr=False
    )
    """reference to its singular resolution"""

    synthesized_types: dict[AstExpr, FpyType] = field(default_factory=dict)
    """expr to its fprime type, before type conversions are applied"""

    op_intermediate_types: dict[AstOp, FpyType] = field(default_factory=dict)
    """the intermediate type that all args should be converted to for the given op"""

    op_cases: dict[AstOp, OpCase] = field(default_factory=dict)
    """the case each op is evaluated by, given its intermediate type"""

    expr_explicit_casts: list[AstExpr] = field(default_factory=list)
    """a list of nodes which are explicit casts"""
    contextual_types: dict[AstExpr, FpyType] = field(default_factory=dict)
    """expr to fprime type it will end up being on the stack after type conversions"""

    const_expr_values: dict[AstExpr, FpyValue | None] = field(default_factory=dict)
    """expr to the fprime value it will end up being on the stack after type conversions.
    None if unsure at compile time.  NOTHING_VALUE for void expressions."""

    type_ctors: dict[FpyType, TypeCtorSymbol] = field(default_factory=dict)
    """each struct and array type -> its type constructor"""

    resolved_args: dict[Ast, list[AstExpr]] = field(default_factory=dict)
    """Maps function calls (and, until DesugarAnonExprs turns them into type
    constructor calls, anonymous structs and arrays) to resolved arguments in
    positional order. Default values are filled in for arguments not provided
    at the call site."""

    function_global_uses: dict[AstDef, list[VariableSymbol]] = field(
        default_factory=dict
    )
    """function definition -> globals it reads. Populated with direct uses by
    CollectFunctionGlobalUses, then grown to the transitive closure (globals
    read through called functions too) by ResolveTransitiveGlobalUses."""

    function_callees: dict[AstDef, list[AstDef]] = field(default_factory=dict)
    """function definition -> the user function definitions it directly calls"""

    used_funcs: set[AstDef] = field(default_factory=set)
    """the function definitions with a call site anywhere in the program, i.e.
    the ones a backend must generate code for (over-approximate: includes
    functions called only from unused functions)"""

    does_return: dict[Ast, bool] = field(default_factory=dict)

    backend: BackendState | None = None
    """the state of the backend lowering this program, or None if none is.
    Written and read only by that backend."""

    flags_var: VariableSymbol = None
    """The built-in 'flags' variable ($Flags struct) that controls sequencer behavior."""

    this_seq_arg_specs: list[tuple[str, FpyType]] = field(default_factory=list)
    """Ordered list of (arg_name, arg_type) for sequence parameters.
    Populated during semantic analysis."""

    called_seq_arg_specs: dict[str, list[tuple[str, FpyType]]] = field(
        default_factory=dict
    )
    """Map of a call's onboard binary path (its file_name literal) to the
    target's resolved (arg_name, arg_type) pairs, populated by
    ResolveSequenceDependencies."""

    errors: list[CompileError] = field(default_factory=list)
    """a list of all compile exceptions generated by passes"""

    warnings: list[CompileWarning] = field(default_factory=list)
    """a list of all compiler warnings generated by passes (after filtering out
    ignored ones; escalated ones are appended to `errors` instead)"""

    ignored_warnings: set[WarningType] = field(default_factory=set)
    """warning types to silently drop (`--ignore`)"""

    error_warnings: set[WarningType] = field(default_factory=set)
    """warning types to promote to hard compile errors (`--error`)"""

    import_directories: list[str] = field(default_factory=list)
    """"The import directories are an ordered list of absolute paths of
    directories provided by the environment in which the compiler is
    invoked." (SPEC.md Imports) An absolute import statement's first identifier is
    resolved in each of them in order until it succeeds. Populated from
    `-i/--imports` in the CLI."""

    main_file_dir: str | None = None
    """directory containing the main sequence's file, from which a relative
    import statement's anchor directory is counted. None when compiling from
    a stream (a relative import in the main sequence is then an error)."""

    main_file_path: str | None = None
    """the absolute path of the main sequence's file, so that an import path
    resolving to it is recognized as the main sequence and skipped rather
    than included again. None when compiling from a stream."""

    base_scope: Scope = None
    """the dictionary/builtin scope: the builtin modules in every name group;
    dictionary types; commands/casts/type constructors/macros (callable
    group); and dictionary channels, params, enum constants, constants and
    `flags` (value group), plus the builtin library functions
    (builtin/time.fpy) that DefineFunctions registers via the library root
    block."""

    main_sequence: object = None
    """the SequenceContext for the main (top-level) sequence being compiled."""
    resolved_imports: list = field(default_factory=list, repr=False)
    """each import statement whose import path has resolved to a sequence
    definition (a ResolvedImport), in inner-first order. BindImports
    associates their names once every sequence's definitions have been
    registered (by DefineFunctions / DefineVariables)."""
    loaded_sequences: dict = field(default_factory=dict, repr=False)
    """maps a sequence file (absolute path) -> its SequenceContext: every
    imported sequence file included in the program's AST, plus the main
    sequence when its file is known. An import path resolving to a file in
    this map is skipped rather than included again, so a file is lexed,
    parsed and included once, however many import statements name it, and
    its definitions are shared, never duplicated."""

    next_anon_var_id: int = 0

    def new_anonymous_variable_name(self) -> str:
        id = self.next_anon_var_id
        self.next_anon_var_id += 1
        return f"$value{id}"

    def err(self, msg, n):
        """adds a compile exception to internal state"""
        self.errors.append(CompileError(msg, n))

    def err_if_builtin_module(self, name: str, n) -> bool:
        """adds a compile exception and returns True if *name*, which the
        definition at *n* introduces, is the name of a builtin module"""
        if name not in BUILTIN_MODULE_NAMES:
            return False
        self.err(
            f"Cannot define '{name}': it is the name of a builtin module",
            n,
        )
        return True

    def warn(self, type: WarningType, msg, n):
        """Record a warning of the given type"""
        if type in self.ignored_warnings:
            return
        if type in self.error_warnings:
            self.errors.append(CompileError(f"{msg} [{type.value}]", n))
            return
        self.warnings.append(CompileWarning(type, msg, n))


def _validate_and_replace_type(
    type_dict: dict[str, FpyType],
    name: str,
    canonical: FpyType,
    required: bool = True,
    constants: Iterable[str] = (),
) -> None:
    """Validate that a type in the dictionary matches the canonical
    definition, then replace it with the canonical version.

    An enum must define each constant named in *constants*, the ones the
    compiler itself uses. Its constant values, any further constants and its
    representation type are taken from the dictionary.

    Raises DictionaryError (with a user-facing explanation) if the dictionary
    defines the type incompatibly with the canonical version, or omits it
    while *required*. A non-required type absent from the dictionary is left
    absent (the canonical definition stands unchecked)."""
    if name not in type_dict:
        if not required:
            return
        raise DictionaryError(name, "The dictionary does not define this type at all.")
    dict_type = type_dict[name]
    if dict_type.kind != canonical.kind:
        raise DictionaryError(
            name,
            f"The dictionary defines it as a {dict_type.kind.name} type, "
            f"but Fpy expects a {canonical.kind.name} type.",
        )
    if canonical.kind == TypeKind.STRUCT:
        if dict_type.members != canonical.members:
            raise DictionaryError(
                name,
                f"Its struct members do not match what fpy expects.\n"
                f"    dictionary: {dict_type.members}\n"
                f"    expected:   {canonical.members}",
            )
    elif canonical.kind == TypeKind.ENUM:
        missing = [const for const in constants if const not in dict_type.enum_dict]
        if missing:
            raise DictionaryError(
                name,
                f"It must define the constant(s) {', '.join(missing)}, but the "
                f"dictionary defines only {', '.join(dict_type.enum_dict)}.",
            )
        canonical.enum_dict = dict(dict_type.enum_dict)
        canonical.rep_type = dict_type.rep_type
    elif canonical.kind == TypeKind.ARRAY:
        if dict_type.elem_type != canonical.elem_type:
            raise DictionaryError(
                name,
                f"Its element type is {dict_type.elem_type}, "
                f"but Fpy expects {canonical.elem_type}.",
            )
        if dict_type.length != canonical.length:
            raise DictionaryError(
                name,
                f"It has length {dict_type.length}, "
                f"but Fpy expects length {canonical.length}.",
            )
    type_dict[name] = canonical
    # Preserve raw JSON defaults from the dictionary definition on the canonical type
    canonical.json_default = dict_type.json_default


def _update_seq_args_from_dict(dict_type_name_dict: dict[str, FpyType]) -> None:
    """Update the canonical SEQ_ARGS singleton from the dictionary's Svc.SeqArgs.

    The dictionary's `Svc.SeqArgs` defines the actual buffer capacity for this
    deployment.  The compiler adopts that length onto the canonical singleton's
    buffer type so codegen and semantics use the correct size.

    A dictionary that omits `Svc.SeqArgs` (no sequencer in it takes arguments)
    gets the canonical default capacity.  This fallback is temporary: sequence
    arguments are moving to a vector-based type.
    """
    canonical_size_member, canonical_buffer_member = SEQ_ARGS.members
    canonical_buffer_type = canonical_buffer_member.type
    # The member defaults are recomputed from json_default on every load, as
    # the buffer capacity may differ from the previous dictionary's.
    SEQ_ARGS.member_defaults = None
    if "Svc.SeqArgs" not in dict_type_name_dict:
        canonical_buffer_type.length = DEFAULT_SEQ_ARGS_BUFFER_SIZE
        canonical_buffer_type.name = f"Array_U8_{DEFAULT_SEQ_ARGS_BUFFER_SIZE}"
        SEQ_ARGS.json_default = {
            canonical_size_member.name: 0,
            canonical_buffer_member.name: [0] * DEFAULT_SEQ_ARGS_BUFFER_SIZE,
        }
        dict_type_name_dict["Svc.SeqArgs"] = SEQ_ARGS
        return
    dict_seq_args = dict_type_name_dict["Svc.SeqArgs"]
    if dict_seq_args.kind != TypeKind.STRUCT:
        raise DictionaryError(
            "Svc.SeqArgs",
            f"The dictionary defines it as a {dict_seq_args.kind.name} type, "
            f"but Fpy expects a STRUCT type.",
        )
    expected = (
        f"({canonical_size_member.name}: {canonical_size_member.type}, "
        f"{canonical_buffer_member.name}: [N] {canonical_buffer_type.elem_type})"
    )
    members_match = (
        dict_seq_args.members is not None and len(dict_seq_args.members) == 2
    )
    if members_match:
        size_member, buffer_member = dict_seq_args.members
        members_match = (
            size_member.name == canonical_size_member.name
            and size_member.type == canonical_size_member.type
            and buffer_member.name == canonical_buffer_member.name
            and buffer_member.type.kind == TypeKind.ARRAY
            and buffer_member.type.elem_type == canonical_buffer_type.elem_type
        )
    if not members_match:
        raise DictionaryError(
            "Svc.SeqArgs",
            f"Its struct members do not match what fpy expects.\n"
            f"    dictionary: {dict_seq_args.members}\n"
            f"    expected:   {expected}",
        )
    dict_buffer_type = buffer_member.type
    if not dict_buffer_type.length:
        raise DictionaryError(
            "Svc.SeqArgs",
            f"Its {buffer_member.name} member must have a positive length, "
            f"but the dictionary gives it length {dict_buffer_type.length}.",
        )

    # Adopt the dictionary's buffer length onto the canonical buffer singleton.
    canonical_buffer_type.length = dict_buffer_type.length
    canonical_buffer_type.name = f"Array_U8_{dict_buffer_type.length}"

    # Preserve raw JSON defaults from the dictionary so _populate_type_defaults
    # can derive the correct-length buffer default.
    SEQ_ARGS.json_default = dict_seq_args.json_default

    # Replace the dict entry with the canonical singleton.
    dict_type_name_dict["Svc.SeqArgs"] = SEQ_ARGS


def _update_time_context_type_from_dict(
    dict_type_name_dict: dict[str, FpyType],
) -> None:
    """Configure the time member and builtin argument from the dictionary."""
    if "FwTimeContextStoreType" not in dict_type_name_dict:
        return  # Keep the default U8
    ctx_type = dict_type_name_dict["FwTimeContextStoreType"]
    if not ctx_type.is_primitive:
        raise DictionaryError(
            "FwTimeContextStoreType",
            f"It must resolve to a primitive type, but the dictionary defines "
            f"it as {ctx_type}.",
        )
    TIME.members[1].type = ctx_type
    TIME_MACRO.args[2] = ("timeContext", ctx_type, FpyValue(ctx_type, 0))


def _get_elem_type_default(elem_type: FpyType) -> FpyValue:
    """Return the zero/default FpyValue for a primitive, enum, or other element type."""
    if elem_type.kind == TypeKind.BOOL:
        return FpyValue(elem_type, False)
    if elem_type.is_integer:
        return FpyValue(elem_type, 0)
    if elem_type.is_float:
        return FpyValue(elem_type, 0.0)
    if elem_type.kind in (TypeKind.STRING, TypeKind.INTERNAL_STRING):
        return FpyValue(elem_type, "")
    assert (
        elem_type.json_default is not None
    ), f"Element type {elem_type.name} must have json_default"
    return json_default_to_fpy_value(elem_type.json_default, elem_type)


def _derive_elem_defaults(typ: FpyType) -> list[FpyValue]:
    """Derive elem_defaults for a struct member array type (no json_default)."""
    elem_default = _get_elem_type_default(typ.elem_type)
    return [elem_default] * typ.length


def _populate_type_defaults(typ: FpyType) -> None:
    """Populate per-member/per-element defaults on an FpyType from its json_default.

    Sets FpyType.member_defaults for structs and FpyType.elem_defaults for arrays.
    Every type is guaranteed to have a default value.
    """
    if typ.kind == TypeKind.STRUCT:
        if typ.member_defaults is not None:
            return  # Already populated (e.g., built-in FLAGS_TYPE)
        assert typ.json_default is not None, f"Struct {typ.name} must have json_default"
        struct_defaults: dict[str, FpyValue] = {}
        for m in typ.members:
            raw_val = typ.json_default.get(m.name)
            assert (
                raw_val is not None
            ), f"Missing default for member '{m.name}' of struct {typ.name}"
            if m.type.kind == TypeKind.ARRAY and not (
                isinstance(raw_val, list) and len(raw_val) == m.type.length
            ):
                # Struct member arrays (members with a "size" key in the JSON)
                # get wrapped in a struct member array type, but the dictionary's
                # raw default is a single element value rather than an
                # array-shaped value.  Per FPP's spec
                # (see https://github.com/nasa/fpp/issues/925), this single
                # value initializes every element of the member array.
                # We replicate it to build the full array-shaped FpyValue.
                elem_val = json_default_to_fpy_value(raw_val, m.type.elem_type)
                struct_defaults[m.name] = FpyValue(m.type, [elem_val] * m.type.length)
            else:
                struct_defaults[m.name] = json_default_to_fpy_value(raw_val, m.type)
        typ.member_defaults = struct_defaults
    elif typ.kind == TypeKind.ARRAY:
        if typ.json_default is not None:
            default_val = json_default_to_fpy_value(typ.json_default, typ)
            array_defaults = default_val.val  # list of FpyValue
            assert len(array_defaults) == typ.length, (
                f"Dictionary array type {typ.name} has default with "
                f"{len(array_defaults)} elements but declared length {typ.length}"
            )
        else:
            # Struct member array type (no json_default of its own) —
            # derive element defaults from the element type.
            array_defaults = _derive_elem_defaults(typ)
        typ.elem_defaults = tuple(array_defaults)


def _make_type_ctor(name: str, typ: FpyType) -> TypeCtorSymbol | None:
    """Create a TypeCtorSymbol for a type, or return None if it has no callable ctor."""
    if typ.kind == TypeKind.STRUCT:
        args = [(m.name, m.type, typ.member_defaults[m.name]) for m in typ.members]
    elif typ.kind == TypeKind.ARRAY:
        args = [
            ("e" + str(i), typ.elem_type, typ.elem_defaults[i])
            for i in range(typ.length)
        ]
    else:
        return None
    return TypeCtorSymbol(name, typ, args, typ)


def _enum_constants(type_name_dict: dict[str, FpyType]) -> dict[str, FpyValue]:
    """Return each enum constant of the named types, by qualified name."""
    enum_const_name_dict: dict[str, FpyValue] = {}
    for name, typ in type_name_dict.items():
        if typ.kind == TypeKind.ENUM:
            for enum_const_name in typ.enum_dict:
                enum_const_name_dict[name + "." + enum_const_name] = FpyValue(
                    typ, enum_const_name
                )
    return enum_const_name_dict


def _identifiers(
    d: dict, dict_type_name_dict: dict[str, FpyType]
) -> dict[str, FpyValue | UnusableName]:
    """Return the contents of the `ids` builtin module for the loaded
    dictionary *d*, by name in `ids`: each identifier as a constant of its
    identifier type, or as an UnusableName if it is not a value of that
    type."""
    identifiers: dict[str, FpyValue | UnusableName] = {}
    # (name in `ids`, the dictionary's type for the identifiers, the type if
    # the dictionary does not define that one, identifiers by name)
    for kind, type_name, default_type, ids_by_name in (
        ("cmd", "FwOpcodeType", U32, _ids_by_name(d["cmd_name_dict"], "opcode")),
        ("tlm", "FwChanIdType", U32, _ids_by_name(d["ch_name_dict"], "ch_id")),
        ("prm", "FwPrmIdType", U32, _ids_by_name(d["prm_name_dict"], "prm_id")),
        ("event", "FwEventIdType", U32, d["event_ids"]),
        ("record", "FwDpIdType", U32, d["record_ids"]),
        ("container", "FwDpIdType", U32, d["container_ids"]),
        ("packet", "FwTlmPacketizeIdType", U16, d["packet_ids"]),
    ):
        typ = dict_type_name_dict.get(type_name, default_type)
        for name, identifier in ids_by_name.items():
            name_in_ids = f"{kind}.{name}"
            if not typ.is_concrete_integer:
                identifiers[name_in_ids] = UnusableName(
                    f"'ids.{name_in_ids}' has no value: the dictionary's "
                    f"{type_name} is not an integer type"
                )
                continue
            min_value, max_value = typ.value_range()
            if not min_value <= identifier <= max_value:
                identifiers[name_in_ids] = UnusableName(
                    f"'ids.{name_in_ids}' has no value: {identifier} is out "
                    f"of range for the dictionary's {type_name} ({typ.name})"
                )
                continue
            identifiers[name_in_ids] = FpyValue(typ, identifier)
    return identifiers


def _ids_by_name(name_dict: dict, id_attr: str) -> dict[str, int]:
    """Return *id_attr* of each definition in *name_dict*, by name."""
    return {
        name: getattr(definition, id_attr) for name, definition in name_dict.items()
    }


def _name_group_table(
    builtin_modules: dict[str, dict[str, Symbol]], builtins: dict[str, Symbol]
) -> SymbolTable:
    """Return the base scope's table for one name group.

    *builtin_modules* maps the name of each builtin module that holds
    dictionary symbols in the name group to those symbols by qualified name.
    The table holds every one of their names (see merge_builtin_modules),
    then *builtins*, then each builtin module, the later taking the place of
    the earlier where their names meet."""
    modules = {
        name: create_symbol_table(symbols) for name, symbols in builtin_modules.items()
    }
    table = merge_symbol_tables(
        create_symbol_table(builtins), merge_builtin_modules(modules)
    )
    for name in BUILTIN_MODULE_NAMES:
        table[name] = modules.get(name, SymbolTable())
    return table


@lru_cache(maxsize=4)
def _build_global_scopes(
    dictionary: str, default_time_base: str = DEFAULT_TIME_BASE
) -> tuple:
    """
    Build and cache the 3 global scopes, type_name_dict and type_ctors for a
    (dictionary, default time base) pair. Returns tuple of (type_scope,
    callable_scope, values_scope, type_name_dict, type_ctors).
    """
    d = load_dictionary(dictionary)
    cmd_name_dict = d["cmd_name_dict"]
    ch_name_dict = d["ch_name_dict"]
    prm_name_dict = d["prm_name_dict"]
    dict_type_name_dict = d["type_defs"]

    # Update user-configurable bytecode types (FwChanIdType, FwOpcodeType,
    # FwPrmIdType, FwSizeStoreType) from the dictionary before they are used.
    update_configurable_types_from_dict(dict_type_name_dict)

    # Validate the dictionary types the compiler itself uses. Each enum must
    # define the constants named here; everything else about it comes from
    # the dictionary.
    _validate_and_replace_type(
        dict_type_name_dict, "TimeBase", TIME_BASE, constants={"TB_NONE"}
    )
    if default_time_base not in TIME_BASE.enum_dict:
        raise DictionaryError(
            "TimeBase",
            f"The default time base {default_time_base!r} is not one of its "
            f"constants: {', '.join(TIME_BASE.enum_dict)}.",
        )
    _update_time_context_type_from_dict(dict_type_name_dict)
    _validate_and_replace_type(dict_type_name_dict, "Fw.TimeValue", TIME)
    _validate_and_replace_type(
        dict_type_name_dict, "Fw.TimeIntervalValue", TIME_INTERVAL
    )
    # Every command evaluates to Fw.CmdResponse, and an unhandled response is
    # checked against OK.
    _validate_and_replace_type(
        dict_type_name_dict, "Fw.CmdResponse", CMD_RESPONSE, constants={"OK"}
    )
    # The wasm backend's tlm/prm host reads fault unless they report VALID.
    # These are port argument types, so most dictionaries never define them.
    _validate_and_replace_type(
        dict_type_name_dict,
        "Fw.TlmValid",
        TLM_VALID,
        required=False,
        constants={"VALID"},
    )
    _validate_and_replace_type(
        dict_type_name_dict,
        "Fw.ParamValid",
        PARAM_VALID,
        required=False,
        constants={"VALID"},
    )
    # The time builtins return these.
    _validate_and_replace_type(
        dict_type_name_dict,
        "Fw.TimeComparison",
        TIME_COMPARISON,
        constants={"LT", "EQ", "GT", "INCOMPARABLE"},
    )
    # log() defaults its severity to ACTIVITY_HI.
    _validate_and_replace_type(
        dict_type_name_dict,
        "Fw.LogSeverity",
        LOG_SEVERITY,
        required=False,
        constants={"ACTIVITY_HI"},
    )
    # Only its identity matters: a command taking (string, Svc.BlockState,
    # Svc.SeqArgs) runs a sequence.
    _validate_and_replace_type(
        dict_type_name_dict, "Svc.BlockState", BLOCK_STATE, required=False
    )
    _update_seq_args_from_dict(dict_type_name_dict)

    # The types that exist whatever the dictionary defines.
    builtin_type_name_dict: dict[str, FpyType] = {
        # Aliases: Fw.Time -> Fw.TimeValue, Fw.TimeInterval -> Fw.TimeIntervalValue
        "Fw.Time": TIME,
        "Fw.TimeInterval": TIME_INTERVAL,
        **{typ.name: typ for typ in SPECIFIC_NUMERIC_TYPES},
        BOOL.name: BOOL,
        CHECK_STATE.name: CHECK_STATE,
        FLAGS_TYPE.name: FLAGS_TYPE,
        LOG_SEVERITY.name: LOG_SEVERITY,
    }

    # Build the full type dict: start from (now-validated) dictionary types,
    # then layer on builtins and internal types.  Later entries win, so
    # canonical replacements from _validate_and_replace_type are preserved.
    type_name_dict: dict[str, FpyType] = {
        **dict_type_name_dict,
        **builtin_type_name_dict,
    }

    # Populate per-member/per-element defaults on types before building ctors
    for typ in type_name_dict.values():
        _populate_type_defaults(typ)

    # The default time base supersedes the dictionary's timeBase default for
    # the Fw.TimeValue ctor (struct literals coerce through the ctor, so they
    # inherit it too).
    TIME.member_defaults["timeBase"] = FpyValue(TIME_BASE, default_time_base)

    cmd_callable_name_dict: dict[str, CallableSymbol] = {}
    for name, cmd in cmd_name_dict.items():
        args = [(arg_name, arg_type, None) for arg_name, _, arg_type in cmd.arguments]
        # Detect sequence-run commands by matching the 3-arg signature:
        # (fileName: string, block: Svc.BlockState, args: Svc.SeqArgs)
        if (
            len(args) == 3
            and args[0][1].is_string
            and args[1][1].name == "Svc.BlockState"
            and args[2][1].name == "Svc.SeqArgs"
        ):
            # Strip the SeqArgs param; user provides varargs instead
            fixed_args = args[:2]
            cmd_callable_name_dict[name] = CommandSymbol(
                cmd.name, CMD_RESPONSE, fixed_args, cmd, is_seq_run_with_args=True
            )
        else:
            cmd_callable_name_dict[name] = CommandSymbol(
                cmd.name, CMD_RESPONSE, args, cmd
            )

    # A type's constructor is a builtin or a dictionary definition as its type is.
    type_ctors: dict[FpyType, TypeCtorSymbol] = {}
    dict_ctor_name_dict: dict[str, CallableSymbol] = {}
    builtin_ctor_name_dict: dict[str, CallableSymbol] = {}
    for name, typ in type_name_dict.items():
        ctor = _make_type_ctor(name, typ)
        if ctor is None:
            continue
        type_ctors[typ] = ctor
        if name in builtin_type_name_dict:
            builtin_ctor_name_dict[name] = ctor
        else:
            dict_ctor_name_dict[name] = ctor

    builtin_callable_name_dict: dict[str, CallableSymbol] = {
        **{
            typ.name: CastSymbol(typ.name, typ, [("value", I64, None)], typ)
            for typ in SPECIFIC_NUMERIC_TYPES
        },
        **builtin_ctor_name_dict,
        **MACROS,
    }

    # Each name group's table, per SPEC "Builtin modules":
    # 1. type group - leaf nodes are types
    type_scope = _name_group_table(
        {"dict": dict_type_name_dict}, builtin_type_name_dict
    )
    # 2. callable group - leaf nodes are callables
    callable_scope = _name_group_table(
        {"cmd": cmd_callable_name_dict, "dict": dict_ctor_name_dict},
        builtin_callable_name_dict,
    )
    # 3. value group - leaf nodes are values (tlm channels, parameters, enum
    # constants, FPP constants, identifiers)
    values_scope = _name_group_table(
        {
            "tlm": ch_name_dict,
            "prm": prm_name_dict,
            "dict": {**_enum_constants(dict_type_name_dict), **d["constants"]},
        },
        _enum_constants(builtin_type_name_dict),
    )
    values_scope["ids"] = create_symbol_table(_identifiers(d, dict_type_name_dict))

    return (type_scope, callable_scope, values_scope, type_name_dict, type_ctors)


def get_base_compile_state(
    dictionary: str,
    seq_maps: list[tuple[str, str]] | None = None,
    ignored_warnings: set[WarningType] | None = None,
    error_warnings: set[WarningType] | None = None,
    import_directories: list[str] | None = None,
    main_file_dir: str | None = None,
    main_file_path: str | None = None,
    default_time_base: str | None = None,
) -> CompileState:
    """return the initial state of the compiler, based on the given dict path"""
    if default_time_base is None:
        default_time_base = DEFAULT_TIME_BASE
    type_scope, callable_scope, values_scope, type_defs, type_ctors = (
        _build_global_scopes(dictionary, default_time_base)
    )
    # time() is a module-level symbol shared by every cached scope set, so its
    # timeBase default is reapplied on every call: a _build_global_scopes cache
    # hit must still reflect this compile's default time base.
    TIME_MACRO.args[1] = ("timeBase", TIME_BASE, FpyValue(TIME_BASE, default_time_base))
    constants = load_dictionary(dictionary)["constants"]

    def _const_int(key: str, default: int | None) -> int | None:
        """Extract an integer constant value, falling back to *default*."""
        val = constants.get(key)
        if val is None:
            return default
        assert isinstance(
            val.val, int
        ), f"Expected int for constant {key}, got {type(val.val)}"
        return val.val

    # Override the live boolean wire-format constants (read directly by the stateless FpyValue.serialize()) from the dictionary.
    fpy.types.FW_SERIALIZE_TRUE_VALUE = _const_int(
        "FW_SERIALIZE_TRUE_VALUE", DEFAULT_FW_SERIALIZE_TRUE_VALUE
    )
    fpy.types.FW_SERIALIZE_FALSE_VALUE = _const_int(
        "FW_SERIALIZE_FALSE_VALUE", DEFAULT_FW_SERIALIZE_FALSE_VALUE
    )

    # The base scope holds the dictionary/builtin names, split by name group:
    # types in the type group; commands, casts, type constructors and macros in
    # the callable group (plus the builtin library functions once compiled); and
    # dictionary channels, params, enum constants, constants and `flags` in the
    # value group; and the builtin modules in each. It is the parent of every
    # sequence's scope -- the main
    # sequence's main_scope and every imported sequence's -- so those names
    # resolve up the parent chain for all of them, while each sequence's own
    # definitions live in its own child scope, isolated from the rest.
    #
    # The group dicts are copied out of the (lru-cached) module tables so that
    # mutating the base scope during a compile does not corrupt the cache.
    base_scope = Scope()
    base_scope.group(NameGroup.TYPE).update(type_scope)
    base_scope.group(NameGroup.CALLABLE).update(callable_scope)
    base_scope.group(NameGroup.VALUE).update(values_scope)

    state = CompileState(
        type_defs=type_defs,
        type_ctors=type_ctors,
        seq_maps=list(seq_maps) if seq_maps else [],
        max_directives_count=_const_int(
            "Svc.Fpy.MAX_SEQUENCE_STATEMENT_COUNT", DEFAULT_MAX_DIRECTIVES_COUNT
        ),
        max_directive_size=_const_int(
            "Svc.Fpy.MAX_DIRECTIVE_SIZE", DEFAULT_MAX_DIRECTIVE_SIZE
        ),
        max_seq_arg_count=_const_int(
            "Svc.Fpy.MAX_SEQUENCE_ARG_COUNT", DEFAULT_MAX_SEQ_ARG_COUNT
        ),
        max_stack_size=_const_int("Svc.Fpy.MAX_STACK_SIZE", DEFAULT_MAX_STACK_SIZE),
        com_buffer_max_size=_const_int("FW_COM_BUFFER_MAX_SIZE", None),
        cmd_arg_buffer_max_size=_const_int("FW_CMD_ARG_BUFFER_MAX_SIZE", None),
        cmd_names_by_opcode={
            opcode: cmd.name
            for opcode, cmd in load_dictionary(dictionary)["cmd_id_dict"].items()
        },
        ignored_warnings=set(ignored_warnings) if ignored_warnings else set(),
        error_warnings=set(error_warnings) if error_warnings else set(),
        import_directories=list(import_directories) if import_directories else [],
        main_file_dir=main_file_dir,
        main_file_path=main_file_path,
    )
    state.base_scope = base_scope

    # Create the built-in 'flags' variable ($Flags struct). declaration=None
    # marks it as a built-in that is always defined. It lives in the base scope's
    # value group, so it is shared across all sequences.
    flags_var = VariableSymbol("flags", None, None, FLAGS_TYPE, is_global=True)
    base_scope.define(NameGroup.VALUE, "flags", flags_var)
    state.flags_var = flags_var

    return state
