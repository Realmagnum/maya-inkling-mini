#!/usr/bin/env python3
"""CPU-only execution of production handoff code with deterministic allocation faults.

Run: python tools/test_ik2_handoff_failures.py -v
Requires a C++17 compiler, not CUDA, a model, or a GPU. On Windows, discovers
Visual Studio with vswhere and initializes its x64 developer environment.
The companion fixture supplies types/CUDA only; functions and the restore
allocation transaction are extracted verbatim on every run (never copied).
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent


def definition(source: str, signature: str) -> str:
    """Extract a brace-balanced definition, ignoring comments and literals."""
    start = source.index(signature)
    opening = source.index("{", start)
    tokens = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[{}]', re.S)
    depth = 0
    for token in tokens.finditer(source, opening):
        if token.group() == "{":
            depth += 1
        elif token.group() == "}":
            depth -= 1
            if not depth:
                return source[start:token.end()]
    raise ValueError(f"unterminated definition: {signature}")


def compiler() -> tuple[list[str], dict[str, str], bool]:
    env = dict(os.environ)
    if os.name == "nt" and not shutil.which("cl"):
        installer = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio/Installer/vswhere.exe"
        candidates = []
        if installer.exists():
            result = subprocess.run([str(installer), "-latest", "-products", "*", "-requires",
                                     "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                                    capture_output=True, text=True, check=True)
            if result.stdout.strip():
                candidates.append(Path(result.stdout.strip()) / "Common7/Tools/VsDevCmd.bat")
        candidates.extend(Path(os.environ.get("ProgramFiles", r"C:\Program Files")).glob(
            "Microsoft Visual Studio/*/*/Common7/Tools/VsDevCmd.bat"))
        if candidates:
            result = subprocess.run(f'cmd /d /s /c ""{candidates[0]}" -arch=x64 >nul && set"',
                                    capture_output=True, text=True, check=True)
            env = {key.upper(): value for key, value in env.items()}
            env.update((key.upper(), value) for key, value in
                       (line.split("=", 1) for line in result.stdout.splitlines()
                        if "=" in line and not line.startswith("=")))
    if shutil.which("cl", path=env.get("PATH", env.get("Path"))):
        return [shutil.which("cl", path=env.get("PATH", env.get("Path"))), "/nologo", "/std:c++17", "/EHsc", "/W4"], env, True
    for name in ("c++", "g++", "clang++"):
        if shutil.which(name):
            return [name, "-std=c++17", "-Wall", "-Wextra"], env, False
    raise unittest.SkipTest("C++17 compiler not found (install Visual Studio C++ tools or g++)")


class HandoffFailures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        command, env, msvc = compiler()
        cls.tmp = tempfile.TemporaryDirectory(prefix="ik2-handoff-")
        cls.addClassCleanup(cls.tmp.cleanup)
        directory = Path(cls.tmp.name)
        draft = (ROOT / "src/ik2/ik2_draft.cu").read_text(encoding="utf-8")
        header = (ROOT / "src/ik2/ik2_draft.hpp").read_text(encoding="utf-8")
        main = (ROOT / "src/ik2/ik2_main.cu").read_text(encoding="utf-8")
        restore = definition(main, "auto maybe_restore_drafter =")
        # Include all statements after stage_in's catch, including any eager head allocation.
        start = restore.index("g_drafter_staged->d = nullptr;")
        end = restore.index("g_blk.ready = false;")
        fixture = Path(__file__).with_suffix(".cpp").read_text(encoding="utf-8")
        fixture = fixture.replace("// PRODUCTION_STAGED", definition(header, "struct Staged {") + ";")
        fixture = fixture.replace("// PRODUCTION_STAGE_OUT", definition(draft, "Staged* stage_out("))
        fixture = fixture.replace("// PRODUCTION_DESTROY", definition(draft, "void destroy(Drafter*") + "\n" +
                                  definition(draft, "void destroy(Staged*"))
        fixture = fixture.replace("// PRODUCTION_RESTORE", restore[start:end])
        source = directory / "handoff.cpp"
        source.write_text(fixture, encoding="utf-8")
        cls.exe = directory / ("handoff.exe" if os.name == "nt" else "handoff")
        args = [str(source), f"/Fe:{cls.exe}"] if msvc else [str(source), "-o", str(cls.exe)]
        built = subprocess.run(command + args, cwd=directory, env=env, capture_output=True, text=True, timeout=90)
        if built.returncode:
            raise AssertionError(f"CPU fixture compile failed:\n{built.stdout}\n{built.stderr}")

    def run_case(self, case):
        result = subprocess.run([str(self.exe), case], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_first_stage_out_each_allocation_and_cuda_failure(self):
        self.run_case("first")

    def test_reused_stage_out_each_allocation_and_cuda_failure(self):
        self.run_case("reuse")

    def test_successful_staging_copies_and_transfers_ownership(self):
        self.run_case("success")

    def test_restore_head16_and_each_later_buffer_failure(self):
        self.run_case("restore")


if __name__ == "__main__":
    unittest.main()
