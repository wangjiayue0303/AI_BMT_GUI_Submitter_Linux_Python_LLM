"""Power and temperature meters for LLM Serving (optional).

A meter lets an LLM Serving run report device power. Attach one to the
interface, in main.py for the GUI:

    interface = create_openai_chat_completions_interface(FuriosaTelemetryMeter(device_ids=[0]))

or in create_telemetry_meter() of llm_serving/cli/run_llm_serving.py for the CLI.
Without a meter the benchmark runs normally; with power measurement enabled it
only adds a warning that no device was found.

FuriosaTelemetryMeter and NvidiaGPUTelemetryMeter are examples; see "Writing
a meter for another device" below for other hardware.

How AI-BMT uses a meter
-----------------------
- ``measure()`` is called once per sampling interval (100 / 500 / 1000 ms,
  the power sampling setting), only during the measured run of a
  performance run with power measurement enabled.
- It is called on AI-BMT's sampling thread, not on the thread that created
  the meter. Vendor handles that are bound to one thread must be acquired
  inside ``measure()`` (see FuriosaTelemetryMeter).
- It returns one sample per device, each made with ``make_sample()``:
    name           unique, non-empty device name, e.g. "furiosa:0"
    power_w        power in watts, finite and >= 0
    temperature_c  temperature in degrees Celsius, or None if unknown
- Each sampling point adds up the power of all devices and averages their
  temperatures; the result block shows the average power, output tokens / s
  per watt, and the average / maximum temperature.
- If ``measure()`` raises or returns an invalid or empty list, sampling stops
  and the report shows a warning; the benchmark itself still completes.
- ``close()`` is called once after sampling has stopped.

Writing a meter for another device
----------------------------------
Subclass LLMServingTelemetryMeter and implement ``measure()``:

    class MyNPUTelemetryMeter(LLMServingTelemetryMeter):
        def measure(self):
            return [self.make_sample("my_npu:0", power_w=read_power(0), temperature_c=read_temp(0))]

Vendor SDKs are imported inside each meter, so they are only needed for the
meter that is used.
"""

from abc import ABC, abstractmethod
from typing import Iterable, Optional


class LLMServingTelemetryMeter(ABC):
    """Base class of the meters; see the module docstring for the rules."""

    @abstractmethod
    def measure(self):
        """Return a non-empty list of samples, one per device (make_sample())."""
        raise NotImplementedError

    def close(self):
        """Release vendor SDK resources; override only when cleanup is needed."""
        pass

    @staticmethod
    def make_sample(name: str, power_w: float, temperature_c: Optional[float] = None):
        """One device reading in the record type AI-BMT expects."""
        # Imported here so that this module loads without the AI-BMT binary.
        from GUI_Mananger import bmt

        sample = bmt.LLMServingDeviceTelemetry()
        sample.name = name
        sample.powerW = float(power_w)
        if temperature_c is not None:
            sample.temperatureC = float(temperature_c)
        return sample


class FuriosaTelemetryMeter(LLMServingTelemetryMeter):
    """Furiosa NPUs through furiosa_smi_py; device_ids=None reads every device."""

    def __init__(self, device_ids: Optional[Iterable[int]] = None):
        import furiosa_smi_py

        furiosa_smi_py.init()
        available = list(furiosa_smi_py.list_devices())
        if not available:
            raise RuntimeError("No Furiosa NPU devices found.")

        self._device_ids = (
            list(device_ids) if device_ids is not None else list(range(len(available)))
        )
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
            samples.append(
                self.make_sample(
                    f"furiosa:{device_id}",
                    power_w=device.power_consumption(),
                    temperature_c=device.device_temperature().soc_peak(),
                )
            )
        return samples

    def close(self):
        # furiosa_smi_py has no matching shutdown API for its module-level init().
        pass


class NvidiaGPUTelemetryMeter(LLMServingTelemetryMeter):
    """NVIDIA GPUs through nvidia-ml-py; device_ids=None reads every GPU."""

    def __init__(self, device_ids: Optional[Iterable[int]] = None):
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
            samples.append(
                self.make_sample(
                    f"nvidia:{device_id}",
                    # NVML reports milliwatts.
                    power_w=self._pynvml.nvmlDeviceGetPowerUsage(device) / 1000.0,
                    temperature_c=self._pynvml.nvmlDeviceGetTemperature(
                        device, self._pynvml.NVML_TEMPERATURE_GPU
                    ),
                )
            )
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
