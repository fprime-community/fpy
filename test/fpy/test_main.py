import json
import struct
from types import SimpleNamespace
import zlib

import pytest

from fpy import main as fpy_main
from fpy.bytecode.assembler import FOOTER_FORMAT, deserialize_directives
from fpy.bytecode.directives import ConstCmdDirective
import fpy.error as fpy_error
from fpy.test_helpers import default_dictionary


def fake_compile_state(**kwargs):
    """A stand-in CompileState with the attributes compile_main touches."""
    return SimpleNamespace(max_directive_size=2048)


@pytest.mark.parametrize(
    "size,expected",
    [
        (0, "0 B"),
        (512, "512 B"),
        (1024, "1 KB"),
        (1536, "1 KB"),
        (5 * 1024 * 1024, "5 MB"),
    ],
)
def test_human_readable_size(size, expected):
    assert fpy_main.human_readable_size(size) == expected


def test_compile_main_seq_maps(monkeypatch, tmp_path, capsys):
    """Repeated --seq-map values are parsed in order and passed to
    get_base_compile_state."""
    input_path = tmp_path / "seq.fpy"
    input_path.write_text("content")
    dict_path = tmp_path / "dict.json"
    dict_path.write_text("{}")

    monkeypatch.setattr(fpy_main, "text_to_ast", lambda text: "AST")

    captured = {}

    def fake_get_base_compile_state(dictionary, seq_maps=None, **kwargs):
        captured["seq_maps"] = seq_maps
        return fake_compile_state()

    monkeypatch.setattr(fpy_main, "get_base_compile_state", fake_get_base_compile_state)
    monkeypatch.setattr(fpy_main, "analyze_ast", lambda body, state: state)
    monkeypatch.setattr(
        fpy_main,
        "analysis_to_fpybc_directives",
        lambda state: (["directive"], []),
    )
    monkeypatch.setattr(
        fpy_main,
        "serialize_directives",
        lambda directives, arg_specs, **kwargs: (b"\x01", 0x1),
    )

    fpy_main.compile_main(
        [
            str(input_path),
            "--dictionary",
            str(dict_path),
            "--seq-map",
            "a=b",
            "--seq-map",
            "c=d",
        ]
    )

    assert captured["seq_maps"] == [("a", "b"), ("c", "d")]


def test_compile_main_invalid_seq_map(monkeypatch, tmp_path, capsys):
    """A --seq-map value with no '=' is reported to stderr and exits 1."""
    input_path = tmp_path / "seq.fpy"
    input_path.write_text("content")
    dict_path = tmp_path / "dict.json"
    dict_path.write_text("{}")

    with pytest.raises(SystemExit) as exc:
        fpy_main.compile_main(
            [
                str(input_path),
                "--dictionary",
                str(dict_path),
                "--seq-map",
                "nomapping",
            ]
        )

    assert exc.value.code == 1
    assert "Invalid --seq-map value" in capsys.readouterr().err


def _run_compile_capturing_kwargs(monkeypatch, argv):
    """Invoke compile_main with the codegen chain stubbed out, returning the
    kwargs get_base_compile_state was called with."""
    monkeypatch.setattr(fpy_main, "text_to_ast", lambda text: "AST")

    captured_kwargs = {}

    def fake_get_base_compile_state(dictionary, seq_maps=None, **kwargs):
        captured_kwargs.update(kwargs)
        return fake_compile_state()

    monkeypatch.setattr(fpy_main, "get_base_compile_state", fake_get_base_compile_state)
    monkeypatch.setattr(fpy_main, "analyze_ast", lambda body, state: state)
    monkeypatch.setattr(
        fpy_main,
        "analysis_to_fpybc_directives",
        lambda state: (["directive"], []),
    )
    monkeypatch.setattr(
        fpy_main,
        "serialize_directives",
        lambda directives, arg_specs, **kwargs: (b"\x01", 0x1),
    )

    fpy_main.compile_main(argv)
    return captured_kwargs


def test_compile_main_include_dirs_are_import_directories(monkeypatch, tmp_path):
    """The import directories are exactly the resolved -i/--imports dirs, in
    order; the input file's own dir is NOT among them (it anchors relative
    imports instead, via main_file_dir)."""
    input_path = tmp_path / "sub" / "seq.fpy"
    input_path.parent.mkdir()
    input_path.write_text("content")
    dict_path = tmp_path / "dict.json"
    dict_path.write_text("{}")
    inc_a = tmp_path / "inc_a"
    inc_b = tmp_path / "inc_b"
    inc_a.mkdir()
    inc_b.mkdir()

    captured_kwargs = _run_compile_capturing_kwargs(
        monkeypatch,
        [
            str(input_path),
            "--dictionary",
            str(dict_path),
            "-i",
            str(inc_a),
            "--imports",
            str(inc_b),
        ],
    )

    assert captured_kwargs["import_directories"] == [
        str(inc_a.resolve()),
        str(inc_b.resolve()),
    ]
    assert captured_kwargs["main_file_dir"] == str(input_path.parent.resolve())


def test_compile_main_duplicate_includes_are_deduped(monkeypatch, tmp_path):
    """A repeated -i directory (even spelled differently) collapses to one
    import-directory entry after resolution: it carries no information."""
    input_path = tmp_path / "seq.fpy"
    input_path.write_text("content")
    dict_path = tmp_path / "dict.json"
    dict_path.write_text("{}")
    inc = tmp_path / "inc"
    inc.mkdir()

    captured_kwargs = _run_compile_capturing_kwargs(
        monkeypatch,
        [
            str(input_path),
            "--dictionary",
            str(dict_path),
            "-i",
            str(inc),
            "-i",
            str(tmp_path / "inc" / ".." / "inc"),
        ],
    )

    assert captured_kwargs["import_directories"] == [str(inc.resolve())]


def test_compile_main_no_includes_means_no_import_directories(monkeypatch, tmp_path):
    """With no -i flags, there are no import directories; the input file's
    own dir still anchors its relative imports."""
    input_path = tmp_path / "seq.fpy"
    input_path.write_text("content")
    dict_path = tmp_path / "dict.json"
    dict_path.write_text("{}")

    captured_kwargs = _run_compile_capturing_kwargs(
        monkeypatch,
        [
            str(input_path),
            "--dictionary",
            str(dict_path),
        ],
    )

    assert captured_kwargs["import_directories"] == []
    assert captured_kwargs["main_file_dir"] == str(input_path.parent.resolve())


def test_compile_main_time_base(monkeypatch, tmp_path):
    """--time-base is forwarded as default_time_base; without the flag the
    default is TB_WORKSTATION_TIME."""
    input_path = tmp_path / "seq.fpy"
    input_path.write_text("content")
    dict_path = tmp_path / "dict.json"
    dict_path.write_text("{}")

    captured_kwargs = _run_compile_capturing_kwargs(
        monkeypatch,
        [str(input_path), "--dictionary", str(dict_path)],
    )
    assert captured_kwargs["default_time_base"] == "TB_WORKSTATION_TIME"

    captured_kwargs = _run_compile_capturing_kwargs(
        monkeypatch,
        [
            str(input_path),
            "--dictionary",
            str(dict_path),
            "--time-base",
            "TB_SC_TIME",
        ],
    )
    assert captured_kwargs["default_time_base"] == "TB_SC_TIME"


def test_compile_main_missing_input(tmp_path, capsys):
    missing = tmp_path / "missing.fpy"
    dict_path = tmp_path / "dict.json"
    with pytest.raises(SystemExit) as exc:
        fpy_main.compile_main(
            [
                str(missing),
                "--dictionary",
                str(dict_path),
            ]
        )
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "does not exist" in captured.out


def test_compile_main_fpyasm_output(monkeypatch, tmp_path, capsys):
    """--emit fpyasm writes the assembly text and does not serialize a binary."""
    input_path = tmp_path / "seq.fpy"
    input_path.write_text("content")
    dict_path = tmp_path / "dict.json"
    dict_path.write_text("{}")

    monkeypatch.setattr(fpy_error, "debug", False, raising=False)
    monkeypatch.setattr(fpy_main, "text_to_ast", lambda text: "AST")
    monkeypatch.setattr(
        fpy_main,
        "get_base_compile_state",
        lambda dictionary, seq_maps=None, **kwargs: "STATE",
    )
    monkeypatch.setattr(fpy_main, "analyze_ast", lambda body, state: state)

    def fake_analysis_to_fpybc_directives(state):
        assert state == "STATE"
        return ["directive"], []

    monkeypatch.setattr(
        fpy_main, "analysis_to_fpybc_directives", fake_analysis_to_fpybc_directives
    )
    monkeypatch.setattr(
        fpy_main, "fpybc_directives_to_fpyasm", lambda directives: "FPYASM"
    )

    def fail_serialize(*args):
        raise AssertionError("serialize_directives should not be called")

    monkeypatch.setattr(fpy_main, "serialize_directives", fail_serialize)

    fpy_main.compile_main(
        [
            str(input_path),
            "--dictionary",
            str(dict_path),
            "--emit",
            "fpyasm",
            "--debug",
        ]
    )

    output_path = input_path.with_suffix(".fpyasm")
    assert output_path.read_text() == "FPYASM"
    assert fpy_error.debug is True


def test_compile_main_wat_output(monkeypatch, tmp_path, capsys):
    """--emit wat writes the WebAssembly text to a .wat file."""
    input_path = tmp_path / "seq.fpy"
    input_path.write_text("content")
    dict_path = tmp_path / "dict.json"
    dict_path.write_text("{}")

    monkeypatch.setattr(fpy_main, "text_to_ast", lambda text: "AST")
    monkeypatch.setattr(
        fpy_main,
        "get_base_compile_state",
        lambda dictionary, seq_maps=None, **kwargs: "STATE",
    )
    monkeypatch.setattr(fpy_main, "analyze_ast", lambda body, state: state)

    def fake_analysis_to_wat(state):
        assert state == "STATE"
        return "WAT_TEXT", []

    monkeypatch.setattr(fpy_main, "analysis_to_wat", fake_analysis_to_wat)

    def fail_serialize(*args):
        raise AssertionError("serialize_directives should not be called")

    monkeypatch.setattr(fpy_main, "serialize_directives", fail_serialize)

    fpy_main.compile_main(
        [str(input_path), "--dictionary", str(dict_path), "--emit", "wat"]
    )

    output_path = input_path.with_suffix(".wat")
    assert output_path.read_text() == "WAT_TEXT"
    assert str(output_path) in capsys.readouterr().out


def test_compile_main_binary_output(monkeypatch, tmp_path, capsys):
    input_path = tmp_path / "seq.fpy"
    input_path.write_text("content")
    dict_path = tmp_path / "dict.json"
    dict_path.write_text("{}")

    monkeypatch.setattr(fpy_main, "text_to_ast", lambda text: "AST")
    monkeypatch.setattr(
        fpy_main,
        "get_base_compile_state",
        lambda dictionary, seq_maps=None, **kwargs: fake_compile_state(),
    )
    monkeypatch.setattr(fpy_main, "analyze_ast", lambda body, state: state)
    monkeypatch.setattr(
        fpy_main,
        "analysis_to_fpybc_directives",
        lambda state: (["directive"], []),
    )
    monkeypatch.setattr(
        fpy_main,
        "serialize_directives",
        lambda directives, arg_specs, **kwargs: (b"\x01\x02", 0xABCD),
    )

    fpy_main.compile_main(
        [
            str(input_path),
            "--dictionary",
            str(dict_path),
        ]
    )

    output_path = input_path.with_suffix(".bin")
    assert output_path.read_bytes() == b"\x01\x02"
    captured = capsys.readouterr()
    assert "CRC 0xabcd" in captured.out
    assert "2 B" in captured.out


def test_compile_main_source_map(tmp_path):
    """--source-map writes the fpybin's source map as JSON: its CRC, and one
    entry per directive."""
    input_path = tmp_path / "seq.fpy"
    input_path.write_text("x: U32 = 1\nCdhCore.cmdDisp.CMD_NO_OP()\n")
    map_path = tmp_path / "seq.map.json"

    fpy_main.compile_main(
        [str(input_path), "-d", default_dictionary, "--source-map", str(map_path)]
    )

    data = input_path.with_suffix(".bin").read_bytes()
    directives, _ = deserialize_directives(data)
    source_map = json.loads(map_path.read_text())
    assert source_map["crc"] == zlib.crc32(data[: -struct.calcsize(FOOTER_FORMAT)])
    assert len(source_map["directives"]) == len(directives)
    lines = {e["line"] for e in source_map["directives"] if e is not None}
    assert {1, 2} <= lines
    assert {e["file"] for e in source_map["directives"] if e is not None} == {
        str(input_path)
    }


def test_compile_main_source_map_requires_fpybin(tmp_path, capsys):
    """--source-map with any other --emit is an error."""
    input_path = tmp_path / "seq.fpy"
    input_path.write_text("pass\n")

    with pytest.raises(SystemExit) as exc:
        fpy_main.compile_main(
            [
                str(input_path),
                "-d",
                default_dictionary,
                "--emit",
                "fpyasm",
                "--source-map",
                str(tmp_path / "seq.map.json"),
            ]
        )

    assert exc.value.code == 1
    assert "--source-map is only valid with --emit fpybin" in capsys.readouterr().err
    assert not (tmp_path / "seq.map.json").exists()


def test_assemble_main_missing_input(tmp_path, capsys):
    source = tmp_path / "seq.fpybc"
    with pytest.raises(SystemExit) as exc:
        fpy_main.assemble_main([str(source)])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "does not exist" in captured.out


def test_assemble_main_writes_binary(monkeypatch, tmp_path, capsys):
    source = tmp_path / "seq.fpybc"
    source.write_text("bc")

    monkeypatch.setattr(fpy_main, "fpybc_parse", lambda text: ["body"])
    monkeypatch.setattr(fpy_main, "assemble", lambda body: ["dirs"])
    monkeypatch.setattr(
        fpy_main,
        "serialize_directives",
        lambda directives: (b"\x03\x04\x05", 0x1234),
    )

    fpy_main.assemble_main([str(source)])

    output_path = source.with_suffix(".bin")
    assert output_path.read_bytes() == b"\x03\x04\x05"
    captured = capsys.readouterr()
    assert "CRC 0x1234" in captured.out


def test_disassemble_main_missing_input(tmp_path, capsys):
    source = tmp_path / "seq.bin"
    with pytest.raises(SystemExit) as exc:
        fpy_main.disassemble_main([str(source)])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "does not exist" in captured.out


def test_disassemble_main_writes_text(monkeypatch, tmp_path, capsys):
    source = tmp_path / "seq.bin"
    source.write_bytes(b"data")

    monkeypatch.setattr(fpy_main, "deserialize_directives", lambda data: (["dirs"], []))
    monkeypatch.setattr(fpy_main, "fpybc_directives_to_fpyasm", lambda dirs: "FPYBC")

    fpy_main.disassemble_main([str(source)])

    output_path = source.with_suffix(".fpybc")
    assert output_path.read_text() == "FPYBC"
    captured = capsys.readouterr()
    assert captured.out.strip() == "Done"


# ---------------------------------------------------------------------------
# cmd_main tests
# ---------------------------------------------------------------------------


def test_cmd_main_compiles_and_sends(monkeypatch, capsys):
    """Happy path: compiles the provided source and sends via ZMQ."""
    captured_source = {}

    def fake_text_to_ast(text):
        captured_source["text"] = text
        return "AST"

    monkeypatch.setattr(fpy_main, "text_to_ast", fake_text_to_ast)
    monkeypatch.setattr(
        fpy_main,
        "get_base_compile_state",
        lambda dictionary, seq_maps=None, **kwargs: "STATE",
    )
    monkeypatch.setattr(fpy_main, "analyze_ast", lambda body, state: state)
    monkeypatch.setattr(fpy_main, "is_single_command", lambda state: True)

    directive = ConstCmdDirective(cmd_opcode=0x10006001, args=b"\xab\xcd")

    monkeypatch.setattr(
        fpy_main, "analysis_to_fpybc_directives", lambda state: ([directive], [])
    )

    sent = {}

    def fake_send(cmd_opcode, args, zmq_addr):
        sent["cmd_opcode"] = cmd_opcode
        sent["args"] = args
        sent["zmq_addr"] = zmq_addr

    monkeypatch.setattr(fpy_main, "send_command_zmq", fake_send)

    fpy_main.cmd_main(
        [
            'Ref.cmdSeq0.RUN_ARGS("seq.bin", NO_WAIT, 42)',
            "-d",
            "dict.json",
        ]
    )

    assert captured_source["text"] == 'Ref.cmdSeq0.RUN_ARGS("seq.bin", NO_WAIT, 42)\n'
    assert sent["cmd_opcode"] == 0x10006001
    assert sent["args"] == b"\xab\xcd"
    assert "Sending" in capsys.readouterr().out


def test_cmd_main_compile_error(monkeypatch, capsys):
    """Exit 1 when the compiler raises an error."""
    monkeypatch.setattr(fpy_main, "text_to_ast", lambda text: "AST")
    monkeypatch.setattr(
        fpy_main,
        "get_base_compile_state",
        lambda dictionary, seq_maps=None, **kwargs: "STATE",
    )
    monkeypatch.setattr(fpy_main, "analyze_ast", lambda body, state: state)

    def raise_compile_error(state):
        raise fpy_error.CompileError("bad arg", None)

    monkeypatch.setattr(fpy_main, "analysis_to_fpybc_directives", raise_compile_error)

    with pytest.raises(SystemExit) as exc:
        fpy_main.cmd_main(
            [
                'Ref.cmdSeq0.RUN_ARGS("seq.bin", NO_WAIT, bad_value)',
                "-d",
                "dict.json",
            ]
        )

    assert exc.value.code == 1


def test_cmd_main_non_const_arg(monkeypatch, capsys):
    """Exit 1 when compilation produces a non-const (stack) command."""
    from fpy.bytecode.directives import StackCmdDirective

    monkeypatch.setattr(fpy_main, "text_to_ast", lambda text: "AST")
    monkeypatch.setattr(
        fpy_main,
        "get_base_compile_state",
        lambda dictionary, seq_maps=None, **kwargs: "STATE",
    )
    monkeypatch.setattr(fpy_main, "analyze_ast", lambda body, state: state)
    monkeypatch.setattr(
        fpy_main,
        "analysis_to_fpybc_directives",
        lambda state: ([StackCmdDirective(args_size=10)], []),
    )

    with pytest.raises(SystemExit) as exc:
        fpy_main.cmd_main(
            [
                'Ref.cmdSeq0.RUN_ARGS("seq.bin", NO_WAIT, some_tlm)',
                "-d",
                "dict.json",
            ]
        )

    assert exc.value.code == 1
    assert "Command arguments must be constant expressions" in capsys.readouterr().err


def test_cmd_main_send_failure(monkeypatch, capsys):
    """Exit 1 when the ZMQ send raises an exception."""
    monkeypatch.setattr(fpy_main, "text_to_ast", lambda text: "AST")
    monkeypatch.setattr(
        fpy_main,
        "get_base_compile_state",
        lambda dictionary, seq_maps=None, **kwargs: "STATE",
    )
    monkeypatch.setattr(fpy_main, "analyze_ast", lambda body, state: state)
    monkeypatch.setattr(fpy_main, "is_single_command", lambda state: True)

    directive = ConstCmdDirective(cmd_opcode=0x10006001, args=b"")
    monkeypatch.setattr(
        fpy_main,
        "analysis_to_fpybc_directives",
        lambda state: ([directive], []),
    )

    def fail_send(*a):
        raise ConnectionError("ZMQ not reachable")

    monkeypatch.setattr(fpy_main, "send_command_zmq", fail_send)

    with pytest.raises(SystemExit) as exc:
        fpy_main.cmd_main(
            [
                'Ref.cmdSeq0.RUN_ARGS("seq.bin", NO_WAIT)',
                "-d",
                "dict.json",
            ]
        )

    assert exc.value.code == 1
    assert "Failed to send command" in capsys.readouterr().err


CMD_NO_OP = "CdhCore.cmdDisp.CMD_NO_OP()"


@pytest.mark.parametrize(
    "source",
    [
        # the command would be skipped
        f"False and ({CMD_NO_OP} == Fw.CmdResponse.OK)",
        f"if False:\n    {CMD_NO_OP}",
        f"exit(1)\n{CMD_NO_OP}",
        # the command would be sent more than once
        f"for i in 0..3:\n    {CMD_NO_OP}",
        f"{CMD_NO_OP}\n{CMD_NO_OP}",
        # the command is only part of the program
        f"response: Fw.CmdResponse = {CMD_NO_OP}",
        f"write_to_port(Svc.Fpy.SerialPortIndex.EXAMPLE_PORT_0, {CMD_NO_OP})",
        # no command at all
        "sleep(1)",
        "pass",
    ],
)
def test_cmd_main_rejects_other_than_single_command(source, monkeypatch, capsys):
    """Exit 1 without sending unless the source is just one command call."""
    monkeypatch.setattr(
        fpy_main, "send_command_zmq", lambda *a: pytest.fail("sent a command")
    )

    with pytest.raises(SystemExit) as exc:
        fpy_main.cmd_main([source, "-d", default_dictionary])

    assert exc.value.code == 1
    assert "Expected a single command call" in capsys.readouterr().err


@pytest.mark.parametrize(
    "source, args",
    [
        (CMD_NO_OP, b""),
        (f"# comment\n{CMD_NO_OP}  # comment\n", b""),
        (
            "CdhCore.cmdDisp.CMD_TEST_CMD_1(1 + 1, arg2=2.0, arg3=3)",
            struct.pack(">ifB", 2, 2.0, 3),
        ),
    ],
)
def test_cmd_main_sends_single_command(source, args, monkeypatch):
    """A lone command call is compiled and sent, whatever its arguments' form."""
    sent = []
    monkeypatch.setattr(
        fpy_main, "send_command_zmq", lambda opcode, args, addr: sent.append(args)
    )

    fpy_main.cmd_main([source, "-d", default_dictionary])

    assert sent == [args]


def test_cmd_main_seq_maps(monkeypatch, tmp_path, capsys):
    """Repeated --seq-map values are parsed in order and passed to
    get_base_compile_state."""
    monkeypatch.setattr(fpy_main, "text_to_ast", lambda text: "AST")

    captured = {}

    def fake_get_base_compile_state(dictionary, seq_maps=None, **kwargs):
        captured["seq_maps"] = seq_maps
        return "STATE"

    monkeypatch.setattr(fpy_main, "get_base_compile_state", fake_get_base_compile_state)
    monkeypatch.setattr(fpy_main, "analyze_ast", lambda body, state: state)
    monkeypatch.setattr(fpy_main, "is_single_command", lambda state: True)
    monkeypatch.setattr(
        fpy_main,
        "analysis_to_fpybc_directives",
        lambda state: ([ConstCmdDirective(cmd_opcode=0x10006001, args=b"")], []),
    )
    monkeypatch.setattr(fpy_main, "send_command_zmq", lambda *a: None)

    fpy_main.cmd_main(
        [
            'Ref.cmdSeq0.RUN_ARGS("seq.bin", NO_WAIT)',
            "-d",
            "dict.json",
            "--seq-map",
            "a=b",
            "--seq-map",
            "c=d",
        ]
    )

    assert captured["seq_maps"] == [("a", "b"), ("c", "d")]


def test_cmd_main_zmq_addr(monkeypatch, capsys):
    """--zmq-addr is passed through to send_command_zmq."""
    monkeypatch.setattr(fpy_main, "text_to_ast", lambda text: "AST")
    monkeypatch.setattr(
        fpy_main,
        "get_base_compile_state",
        lambda dictionary, seq_maps=None, **kwargs: "STATE",
    )
    monkeypatch.setattr(fpy_main, "analyze_ast", lambda body, state: state)
    monkeypatch.setattr(fpy_main, "is_single_command", lambda state: True)

    directive = ConstCmdDirective(cmd_opcode=0x10006001, args=b"")
    monkeypatch.setattr(
        fpy_main,
        "analysis_to_fpybc_directives",
        lambda state: ([directive], []),
    )

    sent = {}
    monkeypatch.setattr(
        fpy_main, "send_command_zmq", lambda o, a, addr: sent.update(addr=addr)
    )

    fpy_main.cmd_main(
        [
            'Ref.cmdSeq0.RUN_ARGS("seq.bin", NO_WAIT)',
            "-d",
            "dict.json",
            "--zmq-addr",
            "tcp://192.168.1.1:50050",
        ]
    )

    assert sent["addr"] == "tcp://192.168.1.1:50050"


def test_build_command_packet():
    """Command packet has correct wire format: descriptor(2B) + opcode(4B) + args."""
    import struct

    packet = fpy_main.build_command_packet(0x10006001, b"\x01\x02\x03")

    expected_descriptor = struct.pack(">H", 0)  # FW_PACKET_COMMAND = 0
    expected_opcode = struct.pack(">I", 0x10006001)
    expected_args = b"\x01\x02\x03"

    assert packet == expected_descriptor + expected_opcode + expected_args


def test_frame_packet_for_gds():
    """The GDS transport frame prefixes the packet with its size(4B)."""
    import struct

    framed = fpy_main.frame_packet_for_gds(b"\x01\x02\x03")

    assert framed == struct.pack(">I", 3) + b"\x01\x02\x03"


def _patch_compile_chain(monkeypatch, directive):
    """Stub cmd_main's compile chain to yield the given directive."""
    monkeypatch.setattr(fpy_main, "text_to_ast", lambda text: "AST")
    monkeypatch.setattr(
        fpy_main,
        "get_base_compile_state",
        lambda dictionary, seq_maps=None, **kwargs: "STATE",
    )
    monkeypatch.setattr(fpy_main, "analyze_ast", lambda body, state: state)
    monkeypatch.setattr(fpy_main, "is_single_command", lambda state: True)
    monkeypatch.setattr(
        fpy_main, "analysis_to_fpybc_directives", lambda state: ([directive], [])
    )


def test_cmd_main_emit_stdout(monkeypatch, capsysbinary):
    """--emit stdout writes the binary command packet to stdout, nothing else."""
    directive = ConstCmdDirective(cmd_opcode=0x10006001, args=b"\xab\xcd")
    _patch_compile_chain(monkeypatch, directive)

    fpy_main.cmd_main(
        [
            'Ref.cmdSeq0.RUN_ARGS("seq.bin", NO_WAIT)',
            "-d",
            "dict.json",
            "--emit",
            "stdout",
        ]
    )

    assert capsysbinary.readouterr().out == fpy_main.build_command_packet(
        0x10006001, b"\xab\xcd"
    )


def test_cmd_main_emit_tcp(monkeypatch, capsys):
    """--emit tcp sends via the TCP server, defaulting the address."""
    directive = ConstCmdDirective(cmd_opcode=0x10006001, args=b"\xab")
    _patch_compile_chain(monkeypatch, directive)

    sent = {}

    def fake_send(cmd_opcode, args, host, port):
        sent.update(cmd_opcode=cmd_opcode, args=args, host=host, port=port)

    monkeypatch.setattr(fpy_main, "send_command_tcp", fake_send)

    fpy_main.cmd_main(
        [
            'Ref.cmdSeq0.RUN_ARGS("seq.bin", NO_WAIT)',
            "-d",
            "dict.json",
            "--emit",
            "tcp",
        ]
    )

    assert sent == {
        "cmd_opcode": 0x10006001,
        "args": b"\xab",
        "host": "127.0.0.1",
        "port": 50050,
    }
    assert "Sending" in capsys.readouterr().out


def test_cmd_main_emit_tcp_explicit_addr(monkeypatch, capsys):
    """--tcp-addr overrides the default TCP address."""
    directive = ConstCmdDirective(cmd_opcode=0x10006001, args=b"")
    _patch_compile_chain(monkeypatch, directive)

    sent = {}
    monkeypatch.setattr(
        fpy_main,
        "send_command_tcp",
        lambda o, a, host, port: sent.update(host=host, port=port),
    )

    fpy_main.cmd_main(
        [
            'Ref.cmdSeq0.RUN_ARGS("seq.bin", NO_WAIT)',
            "-d",
            "dict.json",
            "--emit",
            "tcp",
            "--tcp-addr",
            "192.168.1.2:60000",
        ]
    )

    assert sent == {"host": "192.168.1.2", "port": 60000}


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--tcp-addr", "127.0.0.1:50050"],
        ["--emit", "stdout", "--tcp-addr", "127.0.0.1:50050"],
        ["--emit", "tcp", "--zmq-addr", "ipc:///tmp/x"],
        ["--emit", "stdout", "--zmq-addr", "ipc:///tmp/x"],
    ],
)
def test_cmd_main_addr_flag_requires_matching_emit(monkeypatch, capsys, extra_args):
    """An address flag with a mismatched --emit is an error."""
    with pytest.raises(SystemExit) as exc:
        fpy_main.cmd_main(
            [
                'Ref.cmdSeq0.RUN_ARGS("seq.bin", NO_WAIT)',
                "-d",
                "dict.json",
                *extra_args,
            ]
        )

    assert exc.value.code == 1
    assert "is only valid with --emit" in capsys.readouterr().err


def test_cmd_main_invalid_tcp_addr(monkeypatch, capsys):
    """A --tcp-addr without a port is rejected before compiling."""
    with pytest.raises(SystemExit) as exc:
        fpy_main.cmd_main(
            [
                'Ref.cmdSeq0.RUN_ARGS("seq.bin", NO_WAIT)',
                "-d",
                "dict.json",
                "--emit",
                "tcp",
                "--tcp-addr",
                "localhost",
            ]
        )

    assert exc.value.code == 1
    assert "Invalid --tcp-addr format" in capsys.readouterr().err


def test_info_main(tmp_path, capsys):
    """The output covers the code the sequence can execute: its top-level
    code and the functions it can call, wherever they are defined."""
    (tmp_path / "lib.fpy").write_text(
        "def used():\n"
        "    CdhCore.cmdDisp.CMD_NO_OP()\n"
        "\n"
        "def unused():\n"
        "    CdhCore.cmdDisp.CMD_CLEAR_TRACKING()\n"
    )
    (tmp_path / "child.fpy").write_text("sequence(foo: U32, bar: bool)\n")
    input_path = tmp_path / "seq.fpy"
    input_path.write_text(
        "sequence(count: U32, mode: Ref.Choice)\n"
        "from .lib import used\n"
        "\n"
        "def unused():\n"
        "    CdhCore.cmdDisp.CMD_TEST_CMD_1(1, 2.0, 3)\n"
        "\n"
        "used()\n"
        "if CdhCore.cmdDisp.CommandsDispatched > count:\n"
        '    Ref.seqDisp.RUN_ARGS("child.bin", Svc.BlockState.BLOCK, 1, bar=True)\n'
        'Ref.cmdSeq0.RUN("other.bin", Svc.BlockState.NO_BLOCK)\n'
        "if Ref.sendBuffComp.parameter3 > 0:\n"
        '    Ref.cmdSeq0.RUN("other.bin", Svc.BlockState.BLOCK)\n'
    )

    fpy_main.info_main(
        [str(input_path), "-d", default_dictionary, "--seq-map", f"={tmp_path}/"]
    )

    assert json.loads(capsys.readouterr().out) == {
        "arguments": [
            {"name": "count", "type": "U32"},
            {"name": "mode", "type": "Ref.Choice"},
        ],
        "calledSequences": ["child.bin", "other.bin"],
        "imports": [str((tmp_path / "lib.fpy").resolve())],
        "commands": [
            "CdhCore.cmdDisp.CMD_NO_OP",
            "Ref.cmdSeq0.RUN",
            "Ref.seqDisp.RUN_ARGS",
        ],
        "telemetryChannels": ["CdhCore.cmdDisp.CommandsDispatched"],
        "parameters": ["Ref.sendBuffComp.parameter3"],
    }


def test_info_main_empty(tmp_path, capsys):
    """A sequence that uses nothing has every member, each empty."""
    input_path = tmp_path / "seq.fpy"
    input_path.write_text("pass\n")

    fpy_main.info_main([str(input_path), "-d", default_dictionary])

    assert json.loads(capsys.readouterr().out) == {
        "arguments": [],
        "calledSequences": [],
        "imports": [],
        "commands": [],
        "telemetryChannels": [],
        "parameters": [],
    }


def test_info_main_compile_error(tmp_path, capsys):
    """A sequence that does not compile is reported to stderr and exits 1."""
    input_path = tmp_path / "seq.fpy"
    input_path.write_text("not_defined()\n")

    with pytest.raises(SystemExit) as exc:
        fpy_main.info_main([str(input_path), "-d", default_dictionary])

    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "not_defined" in captured.err
