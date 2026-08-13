"""Optional LLM Serving telemetry adapters for AI-BMT submitters.

Pass ``bmt.LLMServingDeviceTelemetry`` as ``sample_type`` so these helpers
return objects that pybind11 can convert to the C++ telemetry contract.
Hardware dependencies are imported lazily and remain optional.
"""

from abc import ABC, abstractmethod
from typing import Callable, Iterable, Optional


class LLMServingTelemetryMeter(ABC):
    """Template for user-defined LLM Serving telemetry meters.

    AI-BMT calls ``measure()`` from its telemetry sampling thread during the
    measured run, then calls ``close()`` once after that thread has stopped.
    Return one sample per device, using unique non-empty names and watts for
    power values.

    ``sample_type`` is a callable that creates one telemetry record. Pass
    ``bmt.LLMServingDeviceTelemetry`` when constructing a meter; ``measure()``
    uses it as ``self._sample_type()`` before filling ``name``, ``powerW``, and
    ``temperatureC``.
    """

    def __init__(self, sample_type: Callable[[], object]):
        if not callable(sample_type):
            raise TypeError("sample_type must be callable")
        self._sample_type = sample_type

    @abstractmethod
    def measure(self):
        """Return a non-empty iterable of LLMServingDeviceTelemetry samples."""
        raise NotImplementedError

    def close(self):
        """Release vendor SDK resources; override only when cleanup is needed."""
        pass


class FuriosaTelemetryMeter(LLMServingTelemetryMeter):
    def __init__(
        self,
        sample_type: Callable[[], object],
        device_ids: Optional[Iterable[int]] = None,
    ):
        super().__init__(sample_type)
        import furiosa_smi_py

        furiosa_smi_py.init()
        available = list(furiosa_smi_py.list_devices())
        if not available:
            raise RuntimeError("No Furiosa NPU devices found.")

        selected_ids = (
            list(device_ids) if device_ids is not None else list(range(len(available)))
        )
        self._device_ids = selected_ids
        # Furiosa DevicePy objects are thread-bound.  AI-BMT invokes measure()
        # from its telemetry sampling thread, so do not retain the handles
        # created while the GUI is being initialized on the main thread.
        self._furiosa_smi_py = furiosa_smi_py

    def measure(self):
        # Acquire handles on the sampling thread.  Reusing DevicePy instances
        # from __init__ causes Furiosa's unsendable-object assertion to panic.
        available = list(self._furiosa_smi_py.list_devices())
        samples = []
        for device_id in self._device_ids:
            if device_id >= len(available):
                raise RuntimeError(
                    f"Furiosa device {device_id} is no longer available."
                )
            device = available[device_id]
            sample = self._sample_type()
            sample.name = f"furiosa:{device_id}"
            sample.powerW = float(device.power_consumption())
            sample.temperatureC = float(device.device_temperature().soc_peak())
            samples.append(sample)
        return samples

    def close(self):
        # furiosa_smi_py has no matching shutdown API for its module-level init().
        pass


class NvidiaGPUTelemetryMeter(LLMServingTelemetryMeter):
    def __init__(
        self,
        sample_type: Callable[[], object],
        device_ids: Optional[Iterable[int]] = None,
    ):
        super().__init__(sample_type)
        # nvidia-ml-py exports the pynvml module name.
        import pynvml

        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()
        if device_count == 0:
            pynvml.nvmlShutdown()
            raise RuntimeError("No NVIDIA GPU devices found.")

        selected_ids = (
            list(device_ids) if device_ids is not None else list(range(device_count))
        )
        invalid = [index for index in selected_ids if index < 0 or index >= device_count]
        if invalid:
            pynvml.nvmlShutdown()
            raise ValueError(
                f"Invalid GPU device ids: {invalid}. "
                f"Available ids: 0-{device_count - 1}"
            )
        self._pynvml = pynvml
        self._device_ids = selected_ids
        self._devices = [
            pynvml.nvmlDeviceGetHandleByIndex(index) for index in selected_ids
        ]
        self._closed = False

    def measure(self):
        samples = []
        for device_id, device in zip(self._device_ids, self._devices):
            sample = self._sample_type()
            sample.name = f"nvidia:{device_id}"
            sample.powerW = float(
                self._pynvml.nvmlDeviceGetPowerUsage(device)
            ) / 1000.0
            sample.temperatureC = float(
                self._pynvml.nvmlDeviceGetTemperature(
                    device, self._pynvml.NVML_TEMPERATURE_GPU
                )
            )
            samples.append(sample)
        return samples

    def close(self):
        if not self._closed:
            self._pynvml.nvmlShutdown()
            self._closed = True

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
