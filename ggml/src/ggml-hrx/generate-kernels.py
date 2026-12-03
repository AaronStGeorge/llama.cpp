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
    for group in groups:
        entries = []
        weight_types = set()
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
            kernels = module.get("kernels", [])
            for kernel in kernels:
                symbol = kernel["symbol"]
                entry = f"[`{symbol}`](<{link}>)"
                if "weight_types" in kernel:
                    types = kernel["weight_types"]
                    if not types or "*" in types:
                        raise ValueError(f"{symbol}: weight_types must list one or more explicit GGML types")
                    weight_types.update(types)
                    matches = " || ".join(f"type == GGML_TYPE_{t}" for t in types)
                    header.append(f"inline constexpr bool {symbol}_supports_weight_type(ggml_type type) {{ return {matches}; }}")
                    entry += " (" + ", ".join(f"`{t}`" for t in types) + ")"
                entries.append(entry)
            for symbol in [kernel["symbol"] for kernel in kernels] + module.get("helpers", []):
                header.append(f"extern const ggml_hrx_loom_compile_options {symbol};")
                cpp.append(f'const ggml_hrx_loom_compile_options {symbol} = '
                           f'{{ {sources[source]}, {deps}, {len(libraries)}, nullptr, 0, "{symbol}" }};')

        for op, handler in group["ops"].items():
            handlers.add(handler)
            if weight_types:
                values = ", ".join(f"GGML_TYPE_{t}" for t in sorted(weight_types))
                header.append(f"inline constexpr ggml_type ggml_hrx_{op.lower()}_weight_types[] = {{ {values} }};")
            cases.append(f"        case GGML_OP_{op}: return {{ ggml_hrx_supports_{handler}, ggml_hrx_op_{handler} }};")
            rows.append(f"| `GGML_OP_{op}` | {len(entries)} | {', '.join(entries)} |")

    for handler in sorted(handlers):
        header.append(f"bool ggml_hrx_supports_{handler}(const ggml_hrx_device_context *, const ggml_tensor *);")
        header.append(f"bool ggml_hrx_op_{handler}(ggml_backend_hrx_context *, const ggml_tensor *);")
    cpp.extend(["", "ggml_hrx_op_handler ggml_hrx_lookup_op(ggml_op op) {", "    switch (op) {",
                *cases, "        default: return {};", "    }", "}"])
    docs = ["<!-- Generated from kernels.json by generate-kernels.py. -->", "", "# HRX Loom kernels", "",
            "| GGML op | Kernels per op | Loom entry points |", "| --- | ---: | --- |", *rows]
    # Make compares the primary output timestamp with every input.
    (output / "ggml-hrx-kernels.cpp").write_text("\n".join(cpp) + "\n", encoding="utf-8")
    for path, lines in [(output / "ggml-hrx-ops.h", header), (inventory, docs)]:
        data = ("\n".join(lines) + "\n").encode("utf-8")
        if not path.exists() or path.read_bytes() != data:
            path.write_bytes(data)


if __name__ == "__main__":
    manifest, output, *inventory = map(Path, sys.argv[1:])
    generate(manifest, output, inventory[0] if inventory else output / "hrx-kernels.md")
