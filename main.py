# Import PyTorch-based examples (the LLM Serving Hugging Face example) before
# GUI_Mananger: importing torch after the AI-BMT module crashes.
#from example.LLM_Serving_Implementation_HuggingFace import create_huggingface_interface
import os
import numpy as np
#import cv2
#import onnxruntime as ort
#from ModelLoadingHelper import DeeplabWithUpsample #this may necessary for loading pth models
from GUI_Mananger import ExecuteGUI, bmt
#from example.Image_Classification_Implementaion import Classification_Implementation, Classification_CustomDataset_Implementation
#from example.Image_Segmentation_Implementation import Segmentation_Implementation, Segmentation_CustomDataset_Implementation
#from example.ObjectDetection_Implementation import ObjectDetection_Implementation, ObjectDetection_CustomDataset_Implementation
#from example.LLM_Implementation_HuggingFace_Decoder import LLM_Implementation_HuggingFace_Decoder
#from example.LLM_Implementation_HuggingFace_Bert import LLM_Implementation_HuggingFace_Bert
from example.LLM_Serving_Implementation import create_openai_chat_completions_interface
#from llm_serving.telemetry import FuriosaTelemetryMeter
#from llm_serving.telemetry import NvidiaGPUTelemetryMeter

if __name__ == "__main__":
    # -- For Single Task --
    #interface = Classification_Implementation()
    #interface = Classification_CustomDataset_Implementation() 
    #interface = ObjectDetection_Implementation()
    #interface = ObjectDetection_CustomDataset_Implementation()
    #interface = Segmentation_Implementation() 
    #interface = Segmentation_CustomDataset_Implementation()
    #interface = LLM_Implementation_HuggingFace_Decoder()
    #interface = LLM_Implementation_HuggingFace_Bert()
    
    # -- For LLM serving --
    # LLM Serving: OpenAI-compatible server, no power meter
    interface = create_openai_chat_completions_interface()

    # LLM Serving with power readings: attach a telemetry meter
    #interface = create_openai_chat_completions_interface(FuriosaTelemetryMeter(device_ids=[0]))
    #interface = create_openai_chat_completions_interface(NvidiaGPUTelemetryMeter(device_ids=[0]))

    # LLM Serving with a local Hugging Face model
    #interface = create_huggingface_interface(device="cuda:0", telemetry_meter=NvidiaGPUTelemetryMeter(device_ids=[0]))
    ExecuteGUI(interface)

    # -- For Multi-Domain Tasks --
    #interface1 = Classification_Implementation()
    #interface2 = ObjectDetection_Implementation()
    #interface3 = Segmentation_Implementation()
    #ExecuteGUI([interface1, interface2, interface3])
    
