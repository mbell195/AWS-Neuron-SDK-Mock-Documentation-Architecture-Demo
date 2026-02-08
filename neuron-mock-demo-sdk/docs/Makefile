# NOTE: Ensure tabs are used for indentation in this file
SPHINXOPTS    ?=
SPHINXBUILD   ?= sphinx-build
SOURCEDIR     = source
BUILDDIR      = build

help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

.PHONY: help Makefile llm-context

# Generates a structured, token-efficient context file for AI Agents (MCP)
llm-context:
	@echo "Generating LLM context file..."
	@mkdir -p $(BUILDDIR)
	@python llm_context_gen.py > $(BUILDDIR)/llm_context.txt
	@echo "Context generated at $(BUILDDIR)/llm_context.txt ($(shell wc -l < $(BUILDDIR)/llm_context.txt 2>/dev/null || echo '?') lines)"

%: Makefile
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)
