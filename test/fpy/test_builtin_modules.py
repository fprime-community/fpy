"""Tests for the builtin modules `cmd`, `tlm`, `prm`, `dict` and `ids` (SPEC.md
"Builtin modules"), and for names that more than one of them holds."""

import json
from pathlib import Path

import pytest

from fpy.bytecode.directives import (
    ConstCmdDirective,
    PushPrmDirective,
    PushTlmValDirective,
)
from fpy.compiler import analysis_to_fpybc_directives, analyze_ast, text_to_ast
from fpy.dictionary import load_dictionary
from fpy.error import CompileError, WarningType
from fpy.state import _build_global_scopes, get_base_compile_state
from fpy.symbols import (
    BUILTIN_MODULE_NAMES,
    SymbolTable,
    UnusableName,
    merge_builtin_modules,
)
from fpy.test_helpers import (
    assert_compile_failure,
    assert_run_success,
    default_dictionary,
    lookup_type,
)
from fpy.types import F32, U16, U32, FpyValue


def _table(**entries) -> SymbolTable:
    table = SymbolTable()
    table.update(entries)
    return table


class TestMergeBuiltinModules:

    def test_name_in_one_module_keeps_its_symbol(self):
        merged = merge_builtin_modules({"tlm": _table(a=1), "prm": _table(b=2)})
        assert merged == _table(a=1, b=2) or dict(merged) == {"a": 1, "b": 2}

    def test_shared_modules_merge(self):
        merged = merge_builtin_modules(
            {"tlm": _table(M=_table(a=1)), "prm": _table(M=_table(b=2))}
        )
        assert dict(merged["M"]) == {"a": 1, "b": 2}

    def test_shared_symbol_name_is_ambiguous(self):
        merged = merge_builtin_modules(
            {"tlm": _table(M=_table(a=1)), "prm": _table(M=_table(a=2))}
        )
        assert merged["M"]["a"] == UnusableName(
            "'M.a' is ambiguous: write 'tlm.M.a' or 'prm.M.a'"
        )

    def test_symbol_and_module_sharing_a_name_is_ambiguous(self):
        merged = merge_builtin_modules(
            {"tlm": _table(M=_table(a=1)), "dict": _table(M=_table(a=_table(X=2)))}
        )
        assert merged["M"]["a"] == UnusableName(
            "'M.a' is ambiguous: write 'tlm.M.a' or 'dict.M.a'"
        )

    def test_three_holders_are_all_named(self):
        merged = merge_builtin_modules(
            {"tlm": _table(a=1), "prm": _table(a=2), "dict": _table(a=3)}
        )
        assert merged["a"] == UnusableName(
            "'a' is ambiguous: write 'tlm.a' or 'prm.a' or 'dict.a'"
        )


class TestQualifiedByBuiltinModule:
    """Every dictionary symbol is named by its builtin module."""

    def test_cmd(self, fprime_test_api):
        assert_run_success(fprime_test_api, "cmd.CdhCore.cmdDisp.CMD_NO_OP()\n")

    def test_cmd_response(self, fprime_test_api):
        seq = """
response: Fw.CmdResponse = cmd.CdhCore.cmdDisp.CMD_NO_OP()
assert response == Fw.CmdResponse.OK
"""
        assert_run_success(fprime_test_api, seq)

    def test_tlm(self, fprime_test_api):
        seq = """
assert tlm.CdhCore.cmdDisp.CommandsDispatched == 7
assert tlm.CdhCore.cmdDisp.CommandsDispatched == CdhCore.cmdDisp.CommandsDispatched
"""
        assert_run_success(
            fprime_test_api,
            seq,
            tlm={"CdhCore.cmdDisp.CommandsDispatched": FpyValue(U32, 7).serialize()},
        )

    def test_prm(self, fprime_test_api):
        seq = """
assert prm.Ref.cmdSeq0.STATEMENT_TIMEOUT_SECS == 2.5
assert prm.Ref.cmdSeq0.STATEMENT_TIMEOUT_SECS == Ref.cmdSeq0.STATEMENT_TIMEOUT_SECS
"""
        assert_run_success(
            fprime_test_api,
            seq,
            prms={"Ref.cmdSeq0.STATEMENT_TIMEOUT_SECS": FpyValue(F32, 2.5).serialize()},
        )

    def test_dict_type_and_enum_constant(self, fprime_test_api):
        seq = """
choice: dict.Ref.Choice = dict.Ref.Choice.TWO
assert choice == Ref.Choice.TWO
"""
        assert_run_success(fprime_test_api, seq)

    def test_dict_constant(self, fprime_test_api):
        seq = """
assert dict.Svc.Fpy.MAX_STACK_SIZE == Svc.Fpy.MAX_STACK_SIZE
"""
        assert_run_success(fprime_test_api, seq)

    def test_dict_type_constructor(self, fprime_test_api):
        seq = """
pair: Ref.ChoicePair = dict.Ref.ChoicePair(Ref.Choice.ONE, Ref.Choice.TWO)
assert pair.firstChoice == Ref.Choice.ONE
assert pair.secondChoice == Ref.Choice.TWO
"""
        assert_run_success(fprime_test_api, seq)

    def test_shadowed_dictionary_name(self, fprime_test_api):
        # A variable may shadow a dictionary name, but not a builtin module.
        seq = """
CdhCore: U32 = 1
assert tlm.CdhCore.cmdDisp.CommandsDispatched == 7
"""
        assert_run_success(
            fprime_test_api,
            seq,
            tlm={"CdhCore.cmdDisp.CommandsDispatched": FpyValue(U32, 7).serialize()},
            expected_warnings={WarningType.SHADOW_VALUE},
        )

    def test_builtin_type_is_not_in_dict(self, fprime_test_api):
        # U32 exists whatever the dictionary defines, so `dict` does not hold it.
        assert_compile_failure(fprime_test_api, "x: dict.U32 = 1\n", match="Unknown")

    def test_module_holds_only_its_own_kind(self, fprime_test_api):
        assert_compile_failure(
            fprime_test_api,
            "x: U32 = prm.CdhCore.cmdDisp.CommandsDispatched\n",
            match="Unknown name",
        )
        assert_compile_failure(
            fprime_test_api,
            "tlm.CdhCore.cmdDisp.CMD_NO_OP()\n",
            match="Unknown name",
        )

    def test_unknown_name_in_module(self, fprime_test_api):
        assert_compile_failure(
            fprime_test_api, "x: U32 = tlm.Nope.nope.Nope\n", match="Unknown name"
        )

    @pytest.mark.parametrize("name", BUILTIN_MODULE_NAMES)
    def test_module_is_not_a_value(self, fprime_test_api, name):
        assert_compile_failure(
            fprime_test_api, f"x: U32 = {name}\n", match="Expected a value"
        )


class TestIds:

    def _dictionary(self):
        return load_dictionary(default_dictionary)

    def test_cmd_opcode(self, fprime_test_api):
        opcode = self._dictionary()["cmd_name_dict"]["CdhCore.cmdDisp.CMD_NO_OP"].opcode
        seq = f"""
opcode: FwOpcodeType = ids.cmd.CdhCore.cmdDisp.CMD_NO_OP
assert opcode == {opcode}
"""
        assert_run_success(fprime_test_api, seq)

    def test_tlm_id(self, fprime_test_api):
        ch_id = self._dictionary()["ch_name_dict"][
            "CdhCore.cmdDisp.CommandsDispatched"
        ].ch_id
        seq = f"""
identifier: FwChanIdType = ids.tlm.CdhCore.cmdDisp.CommandsDispatched
assert identifier == {ch_id}
"""
        assert_run_success(fprime_test_api, seq)

    def test_prm_id(self, fprime_test_api):
        prm_id = self._dictionary()["prm_name_dict"][
            "Ref.cmdSeq0.STATEMENT_TIMEOUT_SECS"
        ].prm_id
        seq = f"""
identifier: FwPrmIdType = ids.prm.Ref.cmdSeq0.STATEMENT_TIMEOUT_SECS
assert identifier == {prm_id}
"""
        assert_run_success(fprime_test_api, seq)

    def test_event_record_and_container_ids(self, fprime_test_api):
        d = self._dictionary()
        seq = f"""
event: FwEventIdType = ids.event.Ref.dpDemo.ColorSelected
record: FwDpIdType = ids.record.Ref.dpDemo.ColorInfoStructRecord
container: FwDpIdType = ids.container.Ref.dpDemo.DpDemoContainer
assert event == {d["event_ids"]["Ref.dpDemo.ColorSelected"]}
assert record == {d["record_ids"]["Ref.dpDemo.ColorInfoStructRecord"]}
assert container == {d["container_ids"]["Ref.dpDemo.DpDemoContainer"]}
"""
        assert_run_success(fprime_test_api, seq)

    def test_event_and_tlm_sharing_a_name(self, fprime_test_api):
        # The dictionary names both an event and a telemetry channel
        # CdhCore.version.FrameworkVersion; each has its own name in `ids`.
        d = self._dictionary()
        name = "CdhCore.version.FrameworkVersion"
        seq = f"""
assert ids.event.{name} == {d["event_ids"][name]}
assert ids.tlm.{name} == {d["ch_name_dict"][name].ch_id}
"""
        assert_run_success(fprime_test_api, seq)

    def test_id_as_command_argument(self, fprime_test_api):
        seq = """
CdhCore.events.SET_ID_FILTER(ids.event.Ref.dpDemo.ColorSelected, Svc.EventManager.Enabled.ENABLED)
"""
        assert_run_success(fprime_test_api, seq)

    def test_id_compared_with_telemetry(self, fprime_test_api):
        opcode = self._dictionary()["cmd_name_dict"]["CdhCore.cmdDisp.CMD_NO_OP"].opcode
        seq = """
assert Ref.cmdSeq0.Debug_NextCmdOpcode == ids.cmd.CdhCore.cmdDisp.CMD_NO_OP
"""
        assert_run_success(
            fprime_test_api,
            seq,
            tlm={
                "Ref.cmdSeq0.Debug_NextCmdOpcode": FpyValue(
                    lookup_type(fprime_test_api, "FwOpcodeType"), opcode
                ).serialize()
            },
        )

    def test_id_is_not_callable(self, fprime_test_api):
        assert_compile_failure(
            fprime_test_api, "ids.cmd.CdhCore.cmdDisp.CMD_NO_OP()\n", match="Unknown"
        )

    def test_unknown_id(self, fprime_test_api):
        assert_compile_failure(
            fprime_test_api,
            "x: U32 = ids.event.CdhCore.cmdDisp.CMD_NO_OP\n",
            match="Unknown name",
        )


class TestBuiltinModuleNamesCannotBeDefined:

    @pytest.mark.parametrize("name", BUILTIN_MODULE_NAMES)
    def test_variable(self, fprime_test_api, name):
        assert_compile_failure(
            fprime_test_api,
            f"{name}: U32 = 1\n",
            match=f"Cannot define '{name}': it is the name of a builtin module",
        )

    @pytest.mark.parametrize("name", BUILTIN_MODULE_NAMES)
    def test_function(self, fprime_test_api, name):
        assert_compile_failure(
            fprime_test_api,
            f"def {name}():\n    pass\n",
            match=f"Cannot define '{name}'",
        )

    @pytest.mark.parametrize("name", BUILTIN_MODULE_NAMES)
    def test_function_parameter(self, fprime_test_api, name):
        assert_compile_failure(
            fprime_test_api,
            f"def f({name}: U32):\n    pass\n",
            match=f"Cannot define '{name}'",
        )

    @pytest.mark.parametrize("name", BUILTIN_MODULE_NAMES)
    def test_local_variable(self, fprime_test_api, name):
        assert_compile_failure(
            fprime_test_api,
            f"def f():\n    {name}: U32 = 1\nf()\n",
            match=f"Cannot define '{name}'",
        )

    @pytest.mark.parametrize("name", BUILTIN_MODULE_NAMES)
    def test_loop_variable(self, fprime_test_api, name):
        assert_compile_failure(
            fprime_test_api,
            f"for {name} in 0..3:\n    pass\n",
            match=f"Cannot define '{name}'",
        )

    @pytest.mark.parametrize("name", BUILTIN_MODULE_NAMES)
    def test_sequence_argument(self, fprime_test_api, name):
        assert_compile_failure(
            fprime_test_api,
            f"sequence({name}: U32)\n",
            match=f"Cannot define '{name}'",
        )

    @pytest.mark.parametrize("name", BUILTIN_MODULE_NAMES)
    def test_import_of_sequence_file(self, fprime_test_api, tmp_path, name):
        (tmp_path / f"{name}.fpy").write_text("def f():\n    pass\n")
        assert_compile_failure(
            fprime_test_api,
            f"import {name}\n",
            match=f"Cannot define '{name}'",
            import_directories=[str(tmp_path)],
        )

    def test_import_of_sequence_file_with_alias(self, fprime_test_api, tmp_path):
        (tmp_path / "tlm.fpy").write_text("def f() -> U32:\n    return 3\n")
        assert_run_success(
            fprime_test_api,
            "import tlm as telemetry\nassert telemetry.f() == 3\n",
            import_directories=[str(tmp_path)],
        )

    def test_import_of_directory(self, fprime_test_api, tmp_path):
        (tmp_path / "cmd").mkdir()
        (tmp_path / "cmd" / "lib.fpy").write_text("def f() -> U32:\n    return 3\n")
        assert_compile_failure(
            fprime_test_api,
            "import cmd.lib\n",
            match="Cannot define 'cmd'",
            import_directories=[str(tmp_path)],
        )
        assert_run_success(
            fprime_test_api,
            "import cmd.lib as lib\nassert lib.f() == 3\n",
            import_directories=[str(tmp_path)],
        )

    def test_import_alias(self, fprime_test_api, tmp_path):
        (tmp_path / "lib.fpy").write_text("def f():\n    pass\n")
        assert_compile_failure(
            fprime_test_api,
            "import lib as prm\n",
            match="Cannot define 'prm'",
            import_directories=[str(tmp_path)],
        )
        assert_compile_failure(
            fprime_test_api,
            "from lib import f as ids\n",
            match="Cannot define 'ids'",
            import_directories=[str(tmp_path)],
        )

    def test_name_inside_an_imported_directory(self, fprime_test_api, tmp_path):
        # Only the name an import introduces into the scope is a definition.
        (tmp_path / "pkg").mkdir()
        (tmp_path / "pkg" / "tlm.fpy").write_text("def f() -> U32:\n    return 3\n")
        assert_run_success(
            fprime_test_api,
            "import pkg.tlm\nassert pkg.tlm.f() == 3\n",
            import_directories=[str(tmp_path)],
        )


def _int_type(name: str, size: int) -> dict:
    return {"name": name, "kind": "integer", "size": size, "signed": False}


CHANNEL = "CdhCore.cmdDisp.CommandsDispatched"
COMMAND = "CdhCore.cmdDisp.CMD_NO_OP"
PARAMETER_ID = 0x7FFF_0001


class TestDictionaryNames:
    """Dictionaries whose names meet one another's, or a builtin module's."""

    @pytest.fixture(autouse=True)
    def clear_dictionary_caches(self):
        load_dictionary.cache_clear()
        _build_global_scopes.cache_clear()
        yield
        load_dictionary.cache_clear()
        _build_global_scopes.cache_clear()
        get_base_compile_state(default_dictionary)

    @pytest.fixture
    def dictionary(self, tmp_path):
        """Returns a function that writes the reference dictionary, as changed
        by the function it is given, and returns the path."""

        def write(change) -> str:
            data = json.loads(Path(default_dictionary).read_text(encoding="utf-8"))
            change(data)
            path = tmp_path / "dictionary.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            return str(path)

        return write

    def _directives(self, dictionary: str, seq: str):
        state = analyze_ast(text_to_ast(seq), get_base_compile_state(dictionary))
        directives, _ = analysis_to_fpybc_directives(state)
        return directives

    def _add_parameter_named_like_channel(self, data):
        data["parameters"].append(
            {"name": CHANNEL, "type": _int_type("U32", 32), "id": PARAMETER_ID}
        )

    def test_channel_and_parameter(self, dictionary):
        path = dictionary(self._add_parameter_named_like_channel)
        with pytest.raises(
            CompileError,
            match=f"'{CHANNEL}' is ambiguous: write 'tlm.{CHANNEL}' or 'prm.{CHANNEL}'",
        ):
            self._directives(path, f"x: U32 = {CHANNEL}\n")

    def test_channel_and_parameter_resolved(self, dictionary):
        path = dictionary(self._add_parameter_named_like_channel)
        ch_id = load_dictionary(path)["ch_name_dict"][CHANNEL].ch_id
        directives = self._directives(
            path, f"x: U32 = tlm.{CHANNEL}\ny: U32 = prm.{CHANNEL}\n"
        )
        assert [
            d.chan_id for d in directives if isinstance(d, PushTlmValDirective)
        ] == [ch_id]
        assert [d.prm_id for d in directives if isinstance(d, PushPrmDirective)] == [
            PARAMETER_ID
        ]

    def test_other_names_are_unaffected(self, dictionary):
        path = dictionary(self._add_parameter_named_like_channel)
        directives = self._directives(
            path,
            "x: U32 = CdhCore.cmdDisp.CommandErrors\nCdhCore.cmdDisp.CMD_NO_OP()\n",
        )
        assert any(isinstance(d, PushTlmValDirective) for d in directives)

    def test_command_and_type_constructor(self, dictionary):
        def change(data):
            data["typeDefinitions"].append(
                {
                    "kind": "struct",
                    "qualifiedName": COMMAND,
                    "members": {"x": {"type": _int_type("U32", 32), "index": 0}},
                    "default": {"x": 0},
                }
            )

        path = dictionary(change)
        with pytest.raises(
            CompileError,
            match=f"'{COMMAND}' is ambiguous: write 'cmd.{COMMAND}' or 'dict.{COMMAND}'",
        ):
            self._directives(path, f"{COMMAND}()\n")

        opcode = load_dictionary(path)["cmd_name_dict"][COMMAND].opcode
        directives = self._directives(
            path, f"cmd.{COMMAND}()\ns: {COMMAND} = dict.{COMMAND}(3)\n"
        )
        assert [
            d.cmd_opcode for d in directives if isinstance(d, ConstCmdDirective)
        ] == [opcode]

    def test_channel_and_enum_constant(self, dictionary):
        def change(data):
            data["typeDefinitions"].append(
                {
                    "kind": "enum",
                    "qualifiedName": "CdhCore.cmdDisp",
                    "representationType": _int_type("U8", 8),
                    "enumeratedConstants": [{"name": "CommandsDispatched", "value": 4}],
                    "default": "CdhCore.cmdDisp.CommandsDispatched",
                }
            )

        path = dictionary(change)
        with pytest.raises(
            CompileError,
            match=f"'{CHANNEL}' is ambiguous: write 'tlm.{CHANNEL}' or 'dict.{CHANNEL}'",
        ):
            self._directives(path, f"x: U32 = {CHANNEL}\n")

        directives = self._directives(
            path,
            f"x: U32 = tlm.{CHANNEL}\ny: CdhCore.cmdDisp = dict.{CHANNEL}\n",
        )
        assert sum(isinstance(d, PushTlmValDirective) for d in directives) == 1

    def test_channel_and_module(self, dictionary):
        # An enum named like the channel makes the name a module of the enum's
        # constants in `dict`, and a telemetry channel in `tlm`.
        def change(data):
            data["typeDefinitions"].append(
                {
                    "kind": "enum",
                    "qualifiedName": CHANNEL,
                    "representationType": _int_type("U8", 8),
                    "enumeratedConstants": [{"name": "X", "value": 4}],
                    "default": f"{CHANNEL}.X",
                }
            )

        path = dictionary(change)
        for seq in (f"x: U32 = {CHANNEL}\n", f"x: {CHANNEL} = {CHANNEL}.X\n"):
            with pytest.raises(
                CompileError,
                match=f"'{CHANNEL}' is ambiguous: write 'tlm.{CHANNEL}' or 'dict.{CHANNEL}'",
            ):
                self._directives(path, seq)

        directives = self._directives(
            path, f"x: U32 = tlm.{CHANNEL}\ny: {CHANNEL} = dict.{CHANNEL}.X\n"
        )
        assert sum(isinstance(d, PushTlmValDirective) for d in directives) == 1

    def test_dictionary_name_that_is_a_builtin_module_name(self, dictionary):
        def change(data):
            data["telemetryChannels"].append(
                {"name": "tlm.Chan", "type": _int_type("U32", 32), "id": 0x7FFF_0002}
            )
            data["commands"].append(
                {
                    "name": "tlm.CMD",
                    "commandKind": "sync",
                    "opcode": 0x7FFF_0003,
                    "formalParams": [],
                }
            )

        path = dictionary(change)
        # The builtin module stands for its name, in every name group.
        with pytest.raises(CompileError, match="Unknown name"):
            self._directives(path, "x: U32 = tlm.Chan\n")
        with pytest.raises(CompileError, match="Unknown name"):
            self._directives(path, "tlm.CMD()\n")

        directives = self._directives(path, "cmd.tlm.CMD()\nx: U32 = tlm.tlm.Chan\n")
        assert [
            d.chan_id for d in directives if isinstance(d, PushTlmValDirective)
        ] == [0x7FFF_0002]
        assert [
            d.cmd_opcode for d in directives if isinstance(d, ConstCmdDirective)
        ] == [0x7FFF_0003]

    def test_builtin_module_name_inside_a_dictionary_name(self, dictionary):
        # Only a definition is barred from a builtin module's name: a struct
        # member, a command argument and a later part of a qualified name are
        # not definitions.
        def change(data):
            data["typeDefinitions"].append(
                {
                    "kind": "struct",
                    "qualifiedName": "Ref.Named",
                    "members": {
                        "cmd": {"type": _int_type("U32", 32), "index": 0},
                        "ids": {"type": _int_type("U32", 32), "index": 1},
                    },
                    "default": {"cmd": 0, "ids": 0},
                }
            )
            data["commands"].append(
                {
                    "name": "Ref.dict.TAKES",
                    "commandKind": "sync",
                    "opcode": 0x7FFF_0003,
                    "formalParams": [{"name": "tlm", "type": _int_type("U32", 32)}],
                }
            )
            data["telemetryChannels"].append(
                {
                    "name": "Ref.prm.Chan",
                    "type": _int_type("U32", 32),
                    "id": 0x7FFF_0002,
                }
            )

        path = dictionary(change)
        directives = self._directives(
            path,
            "s: Ref.Named = {cmd: 1, ids: 2}\n"
            "t: Ref.Named = Ref.Named(cmd=3, ids=s.cmd)\n"
            "Ref.dict.TAKES(tlm=t.ids)\n"
            "x: U32 = Ref.prm.Chan\n",
        )
        assert [
            d.chan_id for d in directives if isinstance(d, PushTlmValDirective)
        ] == [0x7FFF_0002]

    def test_dictionary_name_that_is_a_builtin_function_name(self, dictionary):
        def change(data):
            data["commands"].append(
                {
                    "name": "exit.CMD",
                    "commandKind": "sync",
                    "opcode": 0x7FFF_0003,
                    "formalParams": [],
                }
            )

        path = dictionary(change)
        directives = self._directives(path, "cmd.exit.CMD()\nexit(0)\n")
        assert [
            d.cmd_opcode for d in directives if isinstance(d, ConstCmdDirective)
        ] == [0x7FFF_0003]

    def test_packet_ids(self, dictionary):
        def change(data):
            data["telemetryPacketSets"] = [
                {
                    "name": "Packets",
                    "members": [
                        {"name": "CDH", "id": 1, "group": 1, "members": []},
                        {"name": "Health", "id": 7, "group": 2, "members": []},
                    ],
                    "omitted": [],
                }
            ]

        path = dictionary(change)
        state = analyze_ast(
            text_to_ast(
                "a: FwTlmPacketizeIdType = ids.packet.Packets.CDH\n"
                "b: FwTlmPacketizeIdType = ids.packet.Packets.Health\n"
            ),
            get_base_compile_state(path),
        )
        packet_type = load_dictionary(path)["type_defs"]["FwTlmPacketizeIdType"]
        assert [
            state.const_expr_values[stmt.rhs] for stmt in state.main_block.stmts
        ] == [FpyValue(packet_type, 1), FpyValue(packet_type, 7)]

    def test_packet_id_type_absent_from_dictionary(self, dictionary):
        def change(data):
            data["typeDefinitions"] = [
                definition
                for definition in data["typeDefinitions"]
                if definition["qualifiedName"] != "FwTlmPacketizeIdType"
            ]
            data["telemetryPacketSets"] = [
                {
                    "name": "Packets",
                    "members": [{"name": "CDH", "id": 1, "group": 1, "members": []}],
                    "omitted": [],
                }
            ]

        path = dictionary(change)
        state = analyze_ast(
            text_to_ast("a: U16 = ids.packet.Packets.CDH\n"),
            get_base_compile_state(path),
        )
        assert state.const_expr_values[state.main_block.stmts[0].rhs] == FpyValue(
            U16, 1
        )

    def test_id_out_of_range_for_its_type(self, dictionary):
        def change(data):
            for definition in data["typeDefinitions"]:
                if definition["qualifiedName"] == "FwOpcodeType":
                    definition["type"] = _int_type("U16", 16)
                    definition["underlyingType"] = _int_type("U16", 16)

        path = dictionary(change)
        opcode = load_dictionary(path)["cmd_name_dict"][COMMAND].opcode
        with pytest.raises(
            CompileError,
            match=f"'ids.cmd.{COMMAND}' has no value: {opcode} is out of range "
            r"for the dictionary's FwOpcodeType \(U16\)",
        ):
            self._directives(path, f"x: U32 = ids.cmd.{COMMAND}\n")
        # Only a reference to the identifier is an error.
        self._directives(path, f"x: U32 = ids.tlm.{CHANNEL}\n")
