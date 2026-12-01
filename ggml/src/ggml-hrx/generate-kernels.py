"""Generate HRX op registration, Loom JIT inputs and the kernel inventory."""

import json
import os
import sys
from pathlib import Path


def embed_source(cpp, name, path, data):
    cpp.append(f"static const unsigned char {name}_bytes[] = {{")
    for pos in range(0, len(data), 32):
        cpp.append("    " + ", ".join(map(str, data[pos:pos + 32])) + ",")
    cpp.append("    0\n};")
    cpp.append(f'static constexpr ggml_hrx_loom_source {name} = '
               f'{{ {name}_bytes, sizeof({name}_bytes) - 1, "{path}" }};')


def source_link(path, output):
    try:
        return Path(os.path.relpath(path, output)).as_posix()
    except ValueError:  # Source and build on different Windows drives.
        return path.resolve().as_uri()


def generate(manifest, output, inventory):
    groups = json.loads(manifest.read_text(encoding="utf-8"))
    kernel_dir = manifest.parent / "kernels"
    header = ['#pragma once', '#include "ggml-hrx-common.h"', '']
    cpp = ['#include "ggml-hrx-ops.h"', '']
    sources = {}
    handlers = set()
    cases = []
    rows = []
    n_entries = 0
    n_helpers = 0
    for group in groups:
        entries = []
        helpers = []
        for module in group["modules"]:
            source = module["source"]
            libraries = module.get("libraries", [])
            for path in [source, *libraries]:
                if path not in sources:
                    name = f"source_{len(sources)}"
                    embed_source(cpp, name, path, (kernel_dir / path).read_bytes())
                    sources[path] = name

            deps = "nullptr"
            if libraries:
                deps = f"deps_{len(cpp)}"
                values = ", ".join(sources[path] for path in libraries)
                cpp.append(f"static constexpr ggml_hrx_loom_source {deps}[] = {{ {values} }};")
            link = source_link(kernel_dir / source, inventory.parent)
            for role, refs in (("kernels", entries), ("helpers", helpers)):
                for symbol in module.get(role, []):
                    header.append(f"extern const ggml_hrx_loom_compile_options {symbol};")
                    cpp.append(f'const ggml_hrx_loom_compile_options {symbol} = '
                               f'{{ {sources[source]}, {deps}, {len(libraries)}, nullptr, 0, "{symbol}" }};')
                    refs.append(f"[`{symbol}`](<{link}>)")

        ops = group["ops"]
        for op, handler in ops.items():
            handlers.add(handler)
            cases.append(f"        case GGML_OP_{op}: return {{ ggml_hrx_supports_{handler}, ggml_hrx_op_{handler} }};")
        names = ", ".join(f"`GGML_OP_{op}`" for op in ops)
        rows.append(f"| {names} | {len(entries)} | {', '.join(entries)} | {', '.join(helpers)} |")
        n_entries += len(entries)
        n_helpers += len(helpers)

    for handler in sorted(handlers):
        header.append(f"bool ggml_hrx_supports_{handler}(const ggml_hrx_device_context *, const ggml_tensor *);")
        header.append(f"bool ggml_hrx_op_{handler}(ggml_backend_hrx_context *, const ggml_tensor *);")
    cpp.extend(["", "ggml_hrx_op_handler ggml_hrx_lookup_op(ggml_op op) {", "    switch (op) {",
                *cases, "        default: return {};", "    }", "}"])
    docs = ["<!-- Generated from kernels.json by generate-kernels.py. -->", "", "# HRX Loom kernels", "",
            f"Distinct implementations: {n_entries}. Helper kernels: {n_helpers}.", "",
            "| GGML ops | Kernels per op | Loom entry points | Helpers |", "| --- | ---: | --- | --- |", *rows]
    # Make compares the primary output timestamp with every input.
    (output / "ggml-hrx-kernels.cpp").write_text("\n".join(cpp) + "\n", encoding="utf-8")
    for path, lines in [(output / "ggml-hrx-ops.h", header), (inventory, docs)]:
        data = ("\n".join(lines) + "\n").encode("utf-8")
        if not path.exists() or path.read_bytes() != data:
            path.write_bytes(data)


if __name__ == "__main__":
    manifest, output, *inventory = map(Path, sys.argv[1:])
    generate(manifest, output, inventory[0] if inventory else output / "hrx-kernels.md")
