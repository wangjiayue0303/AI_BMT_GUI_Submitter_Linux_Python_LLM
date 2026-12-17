# Start the AI-BMT LLM Serving GUI. Pick one interface below.
#
# Import PyTorch-based backends (the local Hugging Face example) before
# GUI_Manager: importing torch after the AI-BMT module crashes.
#from example.LLM_Serving_Implementation_HuggingFace import create_huggingface_interface
from GUI_Manager import ExecuteGUI
from example.LLM_Serving_Implementation import create_openai_chat_completions_interface
#from llm_serving.telemetry import FuriosaTelemetryMeter
#from llm_serving.telemetry import NvidiaGPUTelemetryMeter

if __name__ == "__main__":
    # OpenAI-compatible serving endpoint (vLLM, SGLang, ...), no power meter
    interface = create_openai_chat_completions_interface()

    # The same endpoint with power readings: attach a telemetry meter
    #interface = create_openai_chat_completions_interface(FuriosaTelemetryMeter(device_ids=[0]))
    #interface = create_openai_chat_completions_interface(NvidiaGPUTelemetryMeter(device_ids=[0]))

    # A local Hugging Face model instead of a serving endpoint
    #interface = create_huggingface_interface(device="cuda:0", telemetry_meter=NvidiaGPUTelemetryMeter(device_ids=[0]))

    # The exit code is non-zero when the GUI refuses the interface.
    raise SystemExit(ExecuteGUI(interface))
