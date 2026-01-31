import gradio as gr
import torch
from PIL import Image

# Load your custom YOLOv5 model
model = torch.hub.load('ultralytics/yolov5', 'custom', 'best.pt')  # replace 'best.pt' with your weights file

# Detection function
# Note: Gradio infers inputs from function signature, so we accept only 'im'
def yolo(im):
    # Convert input to PIL Image if needed
    if isinstance(im, str):
        im = Image.open(im)
    elif not isinstance(im, Image.Image):
        im = Image.fromarray(im)

    # Fixed size for inference
    size = 640
    max_side = max(im.size)
    scale = size / max_side
    new_size = (int(im.size[0] * scale), int(im.size[1] * scale))
    im_resized = im.resize(new_size, Image.ANTIALIAS)

    # Run inference and render results
    results = model(im_resized)
    results.render()  # draws boxes and labels in results.ims

    # Return a PIL Image
    return Image.fromarray(results.ims[0])

# Gradio interface using legacy components
inputs = gr.inputs.Image(type='pil', label='Original Image')
outputs = gr.outputs.Image(type='pil', label='Detected Output')

iface = gr.Interface(
    fn=yolo,
    inputs=inputs,
    outputs=outputs,
    title='YOLOv5 Fire Detection',
    description='Upload an image to detect fire with YOLOv5.',
    examples=[['pan-fire.jpg'], ['fire-basket.jpg']],
    allow_flagging='never'
)

iface.launch(debug=True, show_error=True)
