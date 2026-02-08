"""
Compiling LLMs for Trainium (Trn1)
==================================

This example demonstrates the standard workflow for preparing a HuggingFace model
for the AWS Trainium architecture by using the Neuron Compiler.
"""
from neuron_core import NeuronCompiler

# 1. Initialize Compiler for Trn1 (Trainium) instances
# Note: Ensure you are running on an instance with sufficient memory (x2gd recommended)
compiler = NeuronCompiler(target_device="trn1")

# 2. Compile a model (Simulated)
# In production, 'bf16' (BFloat16) offers the best performance/accuracy balance for Trainium
neff_file = compiler.compile(model_name="meta-llama/Llama-2-70b", precision="bf16")

print(f"Success! Model compiled to: {neff_file}")
print("You can now load this .neff file into the Neuron Runtime.")
