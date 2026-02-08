# AWS Neuron SDK Mock: Documentation architecture demo

> **Disclaimer:** This is an independent portfolio project. It is not affiliated with, endorsed by, or connected to Amazon Web Services (AWS) or Amazon Annapurna Labs. All AWS service names (Neuron, Trainium, Inferentia) are trademarks of Amazon.com, Inc. and are used here solely for educational and demonstration purposes.

![Build Status](https://img.shields.io/badge/build-passing-green) ![Platform](https://img.shields.io/badge/platform-Trainium%20%7C%20Inferentia-orange) ![Docs](https://img.shields.io/badge/docs-AI%20Ready-blue) ![License](https://img.shields.io/badge/license-MIT-green)

## Project objective

This repository is a **technical portfolio** demonstrating documentation architecture for ML accelerator SDKs.

It demonstrates a "Docs-as-Code" architecture that addresses core challenges in the AWS Neuron documentation space:

1.  **AI-powered documentation:** Automated generation of structured context for LLM agents by using the Model Context Protocol (MCP).
2.  **Performance visualization:** Auto-generated latency histograms for ML profiling by using Sphinx-Gallery.
3.  **Hardware awareness:** API design that mirrors the `torch_neuronx` compilation workflow (Compiler, Runtime, NKI).
4.  **Interactive tutorials:** Jupyter notebook for hands-on Neuron Kernel Interface (NKI) development.
5.  **Documentation standards:** Contributing guide with style guide, terminology table, and PR checklist aligned with the Amazon documentation style.

---

## Design philosophy and Leadership Principles

### 1. Customer Obsession: "Performance is a feature"

AWS Neuron customers (ML engineers) care about token latency and compilation times. Static text does not communicate this effectively.

* **The mechanism:** This project uses **Sphinx-Gallery** with `matplotlib` integration.
* **The result:** Every time the documentation builds, the system runs a benchmark (`examples/plot_inference_latency.py`) and embeds a P99 latency histogram directly into the documentation. The reader sees *actual* performance data, not just claims.

### 2. Invent and Simplify: "Documentation for machines"

Modern documentation must be consumable by IDE agents (Amazon Q, GitHub Copilot), not just humans.

* **The mechanism:** A `llm_context_gen.py` introspection tool and a custom `make llm-context` Makefile target use Python's `inspect` module to extract every class, method signature, and docstring into a structured, token-efficient text file.
* **The result:** A plain-text `llm_context.txt` artifact is generated alongside the HTML, with a `CLASS > METHOD > ARGS > RETURNS` structure and a quick-reference block. AI agents can ingest the full AWS Neuron SDK API without parsing HTML.

### 3. Bias for Action: "Automated safety"

Compiling large models on incorrect instances causes out-of-memory (OOM) errors.

* **The mechanism:** Sphinx `.. warning::` directives are embedded inside the Python docstrings.
* **The result:** Critical hardware warnings (for example, "Run on an `x2gd` instance for 70B models") are coupled tightly to the code. If the code moves, the warning moves. This approach prevents documentation drift.

### 4. Dive Deep: "NKI coverage"

The Neuron Kernel Interface (NKI) is what advanced customers use to maximize performance on NeuronCores.

* **The mechanism:** A `NeuronKernelInterface` class covers all three compute engines (scalar, vector, tensor), with an interactive Jupyter notebook tutorial.
* **The result:** Users can compile, simulate, and visualize custom NKI kernels without Neuron hardware, lowering the barrier to adoption.

### 5. Earn Trust: "Style guide as contract"

When engineers contribute documentation, consistency breaks down without clear standards.

* **The mechanism:** A `CONTRIBUTING.md` defines docstring format, terminology table, admonition rules, inclusive language standards, and a PR checklist aligned with the Amazon documentation style.
* **The result:** Every contributor — human or AI — follows the same conventions, driving documentation quality standards and style guidelines across the project.

---

## Quick start

### Prerequisites

* Python 3.8+
* `pip`

### Install dependencies

```bash
pip install .[docs]
```

### Build the documentation

```bash
# Generate the LLM context file (AI agent support)
cd docs && make llm-context

# Build the HTML documentation (includes Sphinx-Gallery examples)
make html
```

The generated documentation is in **docs/build/html/**. Open **index.html** to view the documentation locally.

### Run an example

```bash
# Run the compilation workflow demo
python examples/plot_compile_workflow.py

# Run the inference latency benchmark (generates a histogram plot)
python examples/plot_inference_latency.py
```

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
