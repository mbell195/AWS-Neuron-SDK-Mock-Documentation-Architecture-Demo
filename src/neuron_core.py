"""
Core module for the Neuron SDK.

This module handles the compilation of Large Language Models (LLMs)
for specific AWS hardware architectures (Trn1, Inf2), and provides
a low-level interface for writing custom Neuron Kernel Interface (NKI) kernels.
"""
from typing import Dict, List, Optional, Callable
import time
import inspect
import numpy as np

class NeuronCompiler:
    """
    Compile PyTorch or JAX models to Neuron Executable File Format (NEFF) artifacts.

    .. warning::
        Compilation can take significant time for models with more than 70B
        parameters. We recommend running this operation on an ``x2gd`` instance
        to avoid out-of-memory (OOM) errors.
    """

    def __init__(self, target_device: str = "trn1"):
        """
        Initialize the compiler for a specific chip architecture.

        Args:
            target_device (str): The target instance type.
                Options: ``'trn1'`` (AWS Trainium), ``'inf2'`` (AWS Inferentia).
                Defaults to ``'trn1'``.
        """
        self.target_device = target_device

    def compile(self, model_name: str, precision: str = "bf16") -> str:
        """
        Compile a model for the target hardware.

        Args:
            model_name (str): The HuggingFace model ID
                (for example, ``'meta-llama/Llama-2-7b'``).
            precision (str): The precision format. Options: ``'fp32'``, ``'bf16'``, ``'fp8'``.
                BFloat16 (``'bf16'``) is recommended for AWS Trainium.

        Returns:
            str: The path to the compiled NEFF artifact.

        Example:
            >>> from neuron_core import NeuronCompiler
            >>> compiler = NeuronCompiler(target_device="trn1")
            >>> neff_path = compiler.compile("gpt2", precision="bf16")
            >>> print(neff_path)
            /opt/neuron/cache/gpt2_trn1_bf16.neff
        """
        print(f"INFO:neuron:Compiling {model_name} for {self.target_device}...")
        # Simulate compile time (sleep is short for demo purposes)
        time.sleep(0.1)
        return f"/opt/neuron/cache/{model_name}_{self.target_device}_{precision}.neff"

class NeuronRuntime:
    """
    Manage loading and inference on NeuronCores.
    """

    def load_neff(self, neff_path: str, core_count: int = 2) -> None:
        """
        Load a compiled NEFF artifact onto NeuronCores.

        Args:
            neff_path (str): The path to the .neff file.
            core_count (int): The number of NeuronCores to use.
                Use 2 cores for pipeline parallelism.
        """
        print(f"INFO:neuron:Loading {neff_path} onto {core_count} cores.")

    def benchmark_inference(self, input_shape: tuple, iterations: int = 100) -> List[float]:
        """
        Run a synthetic benchmark to measure per-token latency.

        Args:
            input_shape (tuple): The tensor shape as (batch_size, sequence_length).
            iterations (int): The number of inference passes to run.

        Returns:
            List[float]: A list of latency measurements in milliseconds.
        """
        # Simulate variance in hardware latency
        base_latency = 15.0  # ms
        noise = np.random.normal(0, 1.5, iterations)
        return [abs(base_latency + n) for n in noise]


class NKIKernel:
    """
    Represent a compiled Neuron Kernel Interface (NKI) kernel.

    NKI kernels are low-level programs that run directly on the
    NeuronCore compute engines (scalar, vector, tensor).

    .. note::
        NKI kernels are typically created by using
        :func:`NeuronKernelInterface.compile_kernel`, not instantiated
        directly.
    """

    def __init__(self, name: str, source: str, tile_size: tuple):
        self.name = name
        self.source = source
        self.tile_size = tile_size
        self._compiled = True

    def __repr__(self) -> str:
        return f"NKIKernel(name='{self.name}', tile={self.tile_size}, compiled={self._compiled})"

    def simulate(self, input_tensor: np.ndarray) -> np.ndarray:
        """
        Run the kernel in simulation mode (CPU fallback).

        Use this method to test kernel logic without access to Neuron hardware.

        Args:
            input_tensor (np.ndarray): The input data matching the kernel's
                expected shape.

        Returns:
            np.ndarray: The simulated output tensor.
        """
        # Simulate a tile-based operation (for example, element-wise ReLU)
        return np.maximum(input_tensor, 0)


class NeuronKernelInterface:
    """
    Write custom kernels by using the Neuron Kernel Interface (NKI).

    NKI provides direct access to NeuronCore hardware engines, enabling
    custom operators for operations not covered by framework-level APIs.
    Use NKI to write custom attention mechanisms, activation functions,
    and other performance-sensitive operations.

    .. warning::
        NKI kernels operate at a low level. Incorrect tile sizes can cause
        silent data corruption. Always validate by using :meth:`simulate_kernel`
        before deploying to hardware.

    Example:
        >>> from neuron_core import NeuronKernelInterface
        >>> nki = NeuronKernelInterface()
        >>> def my_relu(tensor):
        ...     return tensor * (tensor > 0)
        >>> kernel = nki.compile_kernel(my_relu, tile_size=(128, 128))
        >>> print(kernel)
        NKIKernel(name='my_relu', tile=(128, 128), compiled=True)
    """

    SUPPORTED_ENGINES = ["scalar", "vector", "tensor"]
    """list: The three NeuronCore compute engines that NKI can target."""

    def compile_kernel(
        self,
        func: Callable,
        tile_size: tuple = (128, 128),
        engine: str = "tensor",
    ) -> NKIKernel:
        """
        Compile a Python function into an NKI kernel for NeuronCore execution.

        The function operates on NumPy arrays. The compiler maps operations
        onto the specified hardware engine.

        Args:
            func (Callable): A Python function containing the kernel logic.
            tile_size (tuple): The 2D tile dimensions for data partitioning.
                Must be powers of 2. Defaults to ``(128, 128)``.
            engine (str): The target NeuronCore engine.
                Options: ``'scalar'``, ``'vector'``, ``'tensor'``.
                Use ``'tensor'`` for matmul-heavy operations and ``'vector'``
                for element-wise operations.

        Returns:
            NKIKernel: A compiled kernel object ready for simulation or
            hardware execution.

        Raises:
            ValueError: If ``engine`` is not a supported NeuronCore engine.
        """
        if engine not in self.SUPPORTED_ENGINES:
            raise ValueError(
                f"Unsupported engine '{engine}'. Choose from: {self.SUPPORTED_ENGINES}"
            )
        name = func.__name__
        source = inspect.getsource(func)
        print(f"INFO:nki:Compiling kernel '{name}' for {engine} engine (tile={tile_size})")
        time.sleep(0.05)
        return NKIKernel(name=name, source=source, tile_size=tile_size)

    def simulate_kernel(
        self,
        kernel: NKIKernel,
        input_tensor: np.ndarray,
    ) -> np.ndarray:
        """
        Run a compiled NKI kernel in CPU simulation mode.

        Use this method to validate kernel correctness before deploying to
        hardware. Simulation does not reflect actual hardware latency.

        Args:
            kernel (NKIKernel): A kernel returned by :meth:`compile_kernel`.
            input_tensor (np.ndarray): The test input data.

        Returns:
            np.ndarray: The simulated output.

        Example:
            >>> import numpy as np
            >>> from neuron_core import NeuronKernelInterface
            >>> nki = NeuronKernelInterface()
            >>> def relu(x):
            ...     return x * (x > 0)
            >>> kernel = nki.compile_kernel(relu)
            >>> result = nki.simulate_kernel(kernel, np.array([-1.0, 2.0, -3.0, 4.0]))
            >>> print(result)
            [0. 2. 0. 4.]
        """
        print(f"INFO:nki:Simulating kernel '{kernel.name}' on CPU...")
        return kernel.simulate(input_tensor)

    def list_engines(self) -> Dict[str, str]:
        """
        Return descriptions of the three NeuronCore compute engines.

        Returns:
            Dict[str, str]: A mapping of engine name to description.
        """
        return {
            "scalar": "General-purpose engine for control flow and scalar math.",
            "vector": "SIMD engine for element-wise operations (activation, normalization).",
            "tensor": "Systolic array engine for matrix multiply and convolution.",
        }
