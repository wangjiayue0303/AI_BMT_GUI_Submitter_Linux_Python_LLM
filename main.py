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
from example.LLM_Serving_Implementation import (
    create_furiosa_telemetry_meter,
    create_openai_chat_completions_interface,
    #create_nvidia_telemetry_meter
)
#from example.LLM_Serving_Implementation_HuggingFace import create_huggingface_interface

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
    
    telemetry_meter = create_furiosa_telemetry_meter(device_ids=[0])
    interface = create_openai_chat_completions_interface(telemetry_meter)

    #telemetry_meter = create_nvidia_telemetry_meter(device_ids=[0])
    #interface = create_huggingface_interface(device="cuda:0", telemetry_meter=telemetry_meter)
    ExecuteGUI(interface)

    # -- For Multi-Domain Tasks --
    #interface1 = Classification_Implementation()
    #interface2 = ObjectDetection_Implementation()
    #interface3 = Segmentation_Implementation()
    #ExecuteGUI([interface1, interface2, interface3])
    
