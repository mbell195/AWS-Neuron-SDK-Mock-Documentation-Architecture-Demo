"""
LLM Context Generator for the Mock Neuron SDK.

Produces a structured, token-efficient text file from the Python API,
designed for consumption by AI agents (Amazon Q, GitHub Copilot, MCP clients).

Usage:
    python llm_context_gen.py > build/llm_context.txt
"""
import sys
import inspect
import textwrap

sys.path.insert(0, "../src")
import neuron_core


def format_function(name, obj, indent="  "):
    """Extract a clean signature and docstring for a method."""
    try:
        sig = inspect.signature(obj)
    except (ValueError, TypeError):
        sig = "(...)"
    doc = inspect.getdoc(obj) or "No description."
    lines = [f"{indent}{name}{sig}", f"{indent}  {doc}", ""]
    return "\n".join(lines)


def format_class(cls):
    """Extract structured context for a class and all its public methods."""
    sections = []
    class_doc = inspect.getdoc(cls) or "No description."

    # Strip Sphinx directives (.. warning::, .. note::) for LLM clarity
    clean_doc = []
    for line in class_doc.splitlines():
        stripped = line.strip()
        if stripped.startswith(".. "):
            continue
        clean_doc.append(line)
    class_doc = "\n".join(clean_doc).strip()

    sections.append(f"CLASS: {cls.__name__}")
    sections.append(f"  {class_doc}")
    sections.append("")

    # Public methods (skip dunder except __init__)
    for name, method in inspect.getmembers(cls, predicate=inspect.isfunction):
        if name.startswith("_") and name != "__init__":
            continue
        sections.append(format_function(name, method))

    # Class-level attributes with docstrings
    for name, value in vars(cls).items():
        if name.startswith("_"):
            continue
        if isinstance(value, (list, dict, str)) and not callable(value):
            sections.append(f"  ATTRIBUTE: {name} = {repr(value)}")
            sections.append("")

    return "\n".join(sections)


def main():
    header = textwrap.dedent("""\
    # Mock Neuron SDK API Context
    # Generated for AI agent consumption (Model Context Protocol)
    # SDK Version: {version}
    #
    # This file contains structured API reference data optimized for LLMs.
    # It is generated automatically by `make llm-context`.
    # Human-readable docs: see docs/build/html/index.html
    #
    # Components: NeuronCompiler, NeuronRuntime, NeuronKernelInterface (NKI)
    # Hardware Targets: AWS Trainium (trn1), AWS Inferentia (inf2)
    """).format(version=neuron_core.__doc__.strip().splitlines()[0] if neuron_core.__doc__ else "unknown")

    print(header)
    print("=" * 60)
    print()

    # Extract all public classes from the module
    classes = [
        neuron_core.NeuronCompiler,
        neuron_core.NeuronRuntime,
        neuron_core.NKIKernel,
        neuron_core.NeuronKernelInterface,
    ]

    for cls in classes:
        print(format_class(cls))
        print("-" * 60)
        print()

    # Quick-reference summary
    print("QUICK REFERENCE")
    print("  Compile a model:    NeuronCompiler(target_device='trn1').compile('model-name', precision='bf16')")
    print("  Run inference:      NeuronRuntime().load_neff('path.neff', core_count=2)")
    print("  Benchmark latency:  NeuronRuntime().benchmark_inference((batch, seq_len), iterations=100)")
    print("  Write NKI kernel:   NeuronKernelInterface().compile_kernel(func, tile_size=(128,128), engine='tensor')")
    print("  Simulate kernel:    NeuronKernelInterface().simulate_kernel(kernel, input_tensor)")
    print()
    print("SUPPORTED PRECISION FORMATS: fp32, bf16, fp8")
    print("SUPPORTED NKI ENGINES:       scalar, vector, tensor")
    print("SUPPORTED TARGET DEVICES:    trn1 (Trainium), inf2 (Inferentia)")


if __name__ == "__main__":
    main()
