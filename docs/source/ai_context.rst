AI agent context (MCP)
======================

This project supports the **Model Context Protocol** (MCP), enabling AI coding
assistants — such as Amazon Q, GitHub Copilot, and custom MCP clients — to
consume the mock AWS Neuron SDK API reference without parsing HTML.

Why AI-ready documentation?
----------------------------

Traditional documentation targets human readers: styled HTML, navigation
sidebars, and interactive search. AI agents require a different format:

* **Low token overhead:** HTML tags, CSS classes, and JavaScript consume
  context window budget without adding value for an agent.
* **Structured layout:** Agents parse content most effectively when it follows
  predictable ``CLASS > METHOD > ARGS > RETURNS`` patterns.
* **Quick-reference blocks:** A summary section at the end of the file enables
  agents to answer common questions without scanning the full document.

Architecture
------------

The generation pipeline has two stages:

1. **Introspection** — The ``docs/llm_context_gen.py`` script uses Python's
   ``inspect`` module to extract class signatures, method docstrings, and
   attribute metadata from ``neuron_core.py`` at build time.

2. **Normalization** — Sphinx-specific directives (``.. warning::``,
   ``.. note::``) are stripped so the output is plain text, not rST.

.. code-block:: text

   neuron_core.py  ──►  llm_context_gen.py  ──►  build/llm_context.txt
   (source code)        (introspection)          (agent-ready output)

Generate the context file
-------------------------

Run the following command to generate the context file:

.. code-block:: bash

   cd docs && make llm-context

This command generates ``docs/build/llm_context.txt``.

Artifact format
---------------

The output file follows this structure:

.. code-block:: text

   # Neuron SDK API Context
   # Generated for AI agent consumption (Model Context Protocol)
   # SDK Version: ...

   CLASS: NeuronCompiler
     <class docstring>

     __init__(self, target_device='trn1')
       <docstring>

     compile(self, model_name, precision='bf16')
       <docstring>

   ---

   CLASS: NeuronRuntime
     ...

   ---

   QUICK REFERENCE
     Compile a model:    NeuronCompiler(...).compile(...)
     Run inference:      NeuronRuntime().load_neff(...)
     ...

   SUPPORTED PRECISION FORMATS: fp32, bf16, fp8
   SUPPORTED NKI ENGINES:       scalar, vector, tensor
   SUPPORTED TARGET DEVICES:    trn1 (Trainium), inf2 (Inferentia)

Deployment
----------

In the CI/CD pipeline (``.github/workflows/docs.yml``), ``make llm-context``
runs *before* ``make html``. In a production deployment, the artifact would be
served at the following locations:

* ``https://docs.example.com/llm_context.txt`` — direct download
* ``/.well-known/mcp.json`` — MCP service discovery endpoint (future)

Integration example
-------------------

An MCP-compatible agent can fetch and use this context as shown in the
following example:

.. code-block:: python

   import requests

   context = requests.get("https://docs.example.com/llm_context.txt").text

   # Feed into an LLM prompt
   prompt = f"""You are an AWS Neuron expert. Use this API reference:

   {context}

   Question: How do I compile Llama-2 for AWS Trainium with BFloat16?
   """
