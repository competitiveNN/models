"""Guards for the Qwen4-35B serving route: the SYCL engine's --serve and the HTTP server around it.

The route: `run-qwen4-35b-2gpu.sh` writes a run config and starts
`terminal/serve/server.py`, which starts the engine as
`strata-q4-lite --serve <args>` and speaks the engine's line protocol
(INFO / READY / PP / T / STAT / DONE, GEN in, STOP and QUIT).

Each guard below pins one link of that chain, so a change that breaks it says
what broke instead of showing up as a server that never becomes ready.
"""

import json
import os
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PORT = ROOT / "strata-src/engine/src/q4lite/sycl/port"
SERVE = PORT / "q4_serve_sy.hpp"
MAIN = PORT / "q4_main.cpp"
FAMILY = ROOT / "strata-src/terminal/strata_control/qwen4_family.py"
SERVER = ROOT / "strata-src/terminal/serve/server.py"
SCRIPT = ROOT / "run-qwen4-35b-2gpu.sh"


class TestEngineHasServeMode(unittest.TestCase):
    def test_the_port_has_a_serve_header(self):
        self.assertTrue(SERVE.is_file(), f"missing {SERVE}")
        text = SERVE.read_text()
        for token in ("INFO ", "READY ", "PP ", "T ", "STAT ", "DONE ", "GEN ", "QUIT"):
            self.assertIn(token, text, f"the serve protocol lost {token!r}")

    def test_the_info_line_says_what_the_server_reads(self):
        """serve/server.py reads arch, images, loop and spec from the INFO line."""
        text = SERVE.read_text()
        info = re.search(r'proto\("INFO [^"]+', text)
        self.assertIsNotNone(info, "the serve loop prints no INFO line")
        line = info.group(0)
        for field in ("arch=", "backend=", "spec=", "images=", "loop=", "vocab="):
            self.assertIn(field, line, f"the INFO line has no {field}")

    def test_main_wires_the_serve_flag(self):
        text = MAIN.read_text()
        self.assertIn('a == "--serve"', text)
        self.assertIn("o.serve = true", text)
        self.assertIn("ServeCfg sc;", text)
        self.assertIn("q4_serve(eng, sc)", text)

    def test_the_two_card_flags_are_parsed(self):
        text = MAIN.read_text()
        for flag in ("--split", "--device2", "--tp"):
            self.assertIn(f'a == "{flag}"', text, f"the port does not take {flag}")

    def test_the_ple_io_mode_is_parsed(self):
        """--ple-io mmap maps the PLE table into RAM; direct reads it with unbuffered SSD reads."""
        text = MAIN.read_text()
        self.assertIn('a == "--ple-io"', text, "the port does not take --ple-io")
        self.assertIn("PleIo::Mmap", text, "the port does not map the table")
        self.assertIn("io.lock = true", text, "the mapped table is not pinned in RAM")

    def test_the_port_has_no_gguf_model_loader(self):
        """--model takes a .strata build; --native is its alias, not a GGUF trunk view."""
        text = MAIN.read_text()
        self.assertIn('a == "--model"', text)
        self.assertIn('a == "--ple-gguf"', text)
        self.assertIn('a == "--native"', text)
        self.assertNotIn("GGUF model", text)


class TestServerKeepsTheEngineFlags(unittest.TestCase):
    def test_the_two_card_flags_survive_the_argument_filter(self):
        """serve/qwen4_kind.strata_engine_args drops any flag the table does not know."""
        text = FAMILY.read_text()
        block = re.search(r"STRATA_SERVE_FLAGS = .*?STRATA_SERVE_GATED", text, re.S)
        self.assertIsNotNone(block, "the serve flag table is gone")
        for flag in ('"--split"', '"--device2"', '"--tp"', '"--ple-io"'):
            self.assertIn(flag, block.group(0), f"{flag} is not in the serve flag table")
        ignored = re.search(r"STRATA_SERVE_IGNORED = .*?\(\{(.*?)\}\)", text, re.S)
        self.assertIsNotNone(ignored, "the ignored-flag set is gone")
        self.assertNotIn('"--ple-io"', ignored.group(1), "--ple-io is both allowed and ignored")

    def test_the_server_starts_the_engine_in_serve_mode(self):
        text = SERVER.read_text()
        self.assertIn('[exe, "--serve", *args]', text, "the server no longer starts the engine with --serve")


class TestLaunchScript(unittest.TestCase):
    def test_the_script_is_there(self):
        self.assertTrue(SCRIPT.is_file(), f"missing {SCRIPT}")

    def test_the_script_prepares_the_tokenizer_and_the_config(self):
        text = SCRIPT.read_text()
        self.assertIn("extract_hf", text, "the pack tokenizer is never made")
        self.assertIn("qwen35", text, "the tokenizer is not made with the Qwen pre-tokenizer")
        self.assertIn("qwen4exp_q4_lite", text, "the run config does not name the Qwen4 shape")

    def test_long_context_uses_int8_kv_and_larger_chunk(self):
        """256k windows use int8 KV (half the pool) and a 2048-token prefill chunk."""
        text = SCRIPT.read_text()
        self.assertIn("KV_INT8", text)
        self.assertIn('"STRATA_Q4_KV_INT8"', text)
        self.assertIn("CHUNK=2048", text)

    def test_the_generated_config_matches_the_engine(self):
        """A generated config (not committed: it holds absolute paths) must name the engine's own flags."""
        generated = sorted((ROOT / "configs").glob("qwen4-35b-a3b-*-2gpu.json"))
        if not generated:
            self.skipTest("no generated run config (run ./run-qwen4-35b-2gpu.sh --config-only)")
        cfg = json.loads(generated[0].read_text())
        self.assertEqual(cfg.get("backend"), "sycl")
        self.assertEqual(cfg.get("arch"), "qwen4exp_q4_lite")
        self.assertIn("--model", cfg.get("args", []))
        self.assertIn("--ple-gguf", cfg.get("args", []))
        self.assertIn("--max-ctx", cfg.get("args", []))
        args = cfg.get("args", [])
        self.assertIn("--ple-io", args, "the run config does not choose the PLE I/O mode")
        self.assertEqual(args[args.index("--ple-io") + 1], "mmap", "the PLE table is not mapped into RAM")
        env = cfg.get("env", {})
        self.assertEqual(env.get("STRATA_PROMPT_ATTN_XMX"), "32", "the XMX attention cell size is not pinned")
        self.assertEqual(env.get("STRATA_PROMPT_ATTN_ESIMD"), "0", "ESIMD must be off or it overrides XMX")

    def test_the_script_never_writes_into_the_model_folder(self):
        """The converter writes <out>/tokenizer; the model's own HF files must stay untouched."""
        text = SCRIPT.read_text()
        self.assertIn('Q4_TOK_OUT="$(dirname "$TOKENIZER")"', text)
        self.assertIn("runs/qwen4-tokenizer/tokenizer", text)


class TestRuntimePath(unittest.TestCase):
    def test_the_level_zero_runtime_is_on_the_path(self):
        text = SCRIPT.read_text()
        self.assertIn("/opt/intel/oneapi/umf/1.2/lib", text)
        self.assertIn("/opt/intel/oneapi/redist/lib", text)

    def test_both_cards_are_selected(self):
        text = SCRIPT.read_text()
        self.assertIn("level_zero:0;level_zero:1", text)


if __name__ == "__main__":
    unittest.main()
