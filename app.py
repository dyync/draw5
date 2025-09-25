import uvicorn
import time
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from datetime import datetime
import os
import torch
import logging
import re
from PIL import Image
import numpy as np
import cv2

# Set up logging
LOG_PATH = './logs'
LOGFILE_CONTAINER = f'{LOG_PATH}/logfile_container_image_to_drawing.log'
os.makedirs(os.path.dirname(LOGFILE_CONTAINER), exist_ok=True)
logging.basicConfig(
    filename=LOGFILE_CONTAINER, 
    level=logging.INFO, 
    format='[%(asctime)s - %(name)s - %(levelname)s - %(message)s]'
)
logging.info(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] started logging in {LOGFILE_CONTAINER}')

def simple_image_to_drawing(input_image_path):
    """Convert input image to drawing style using traditional image processing"""
    try:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [simple_image_to_drawing] processing: {input_image_path}')
        
        # Read the image
        if isinstance(input_image_path, str):
            image = cv2.imread(input_image_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image = np.array(input_image_path)
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Detect edges using Canny
        edges = cv2.Canny(blurred, 50, 150)
        
        # Invert edges to get drawing-like effect
        drawing = 255 - edges
        
        # Convert back to 3-channel image
        if len(drawing.shape) == 2:
            drawing = cv2.cvtColor(drawing, cv2.COLOR_GRAY2RGB)
        
        # Save the result
        output_path = input_image_path.replace('.png', '_drawing.png')
        result_image = Image.fromarray(drawing)
        result_image.save(output_path)
        
        return output_path
        
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [simple_image_to_drawing] error: {e}')
        raise

def convert_image_to_drawing(input_image_path, output_path=None):
    """Main conversion function"""
    try:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [convert_image_to_drawing] starting conversion...')
        start_time = time.time()
        
        if output_path is None:
            output_path = input_image_path.replace('.png', '_drawing.png')
        
        # Use traditional image processing (since the Space is not a model)
        result_path = simple_image_to_drawing(input_image_path)
        
        processing_time = time.time() - start_time
        
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [convert_image_to_drawing] finished conversion in {processing_time:.2f}s')
        logging.info(f'Conversion completed in {processing_time:.2f}s')
        
        return {
            "output_path": result_path,
            "processing_time": f"{processing_time:.2f}s",
            "status": "success"
        }
        
    except Exception as e:
        error_msg = f'Error converting image: {e}'
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [convert_image_to_drawing] [error]: {error_msg}')
        return {
            "error": error_msg,
            "status": "failed"
        }

def prompt_to_filename(prompt, extension="png", add_timestamp=False):
    """Convert prompt to valid filename"""
    filename = prompt.lower()
    filename = re.sub(r'[^\w\s-]', '', filename)
    filename = re.sub(r'[-\s]+', '_', filename)
    filename = filename.strip('_')

    if add_timestamp:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{filename}_{timestamp}"
    
    return f"{filename}.{extension}"

def save_uploaded_file(uploaded_file, filename):
    """Save uploaded file to disk"""
    try:
        # Create images directory if it doesn't exist
        os.makedirs('./images', exist_ok=True)
        file_path = f'./images/{filename}'
        
        # If it's a string (path), return it
        if isinstance(uploaded_file, str):
            return uploaded_file
            
        # If it's a file-like object, save it
        with open(file_path, 'wb') as f:
            if hasattr(uploaded_file, 'read'):
                f.write(uploaded_file.read())
            else:
                f.write(uploaded_file)
        
        return file_path
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [save_uploaded_file] error: {e}')
        raise

app = FastAPI()

@app.get("/")
async def root():
    return 'Hello from Image to Drawing conversion server!'

@app.get("/images/{image_name}")
async def get_image(image_name: str):
    """Serve generated images"""
    image_path = f"./images/{image_name}"
    if not os.path.exists(image_path):
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(image_path, media_type="image/png")

@app.get("/status")
async def status():
    """Health check endpoint"""
    return JSONResponse({"status": "ok", "timestamp": datetime.now().isoformat()})

@app.post("/convert")
async def convert_image(request: Request):
    """Convert image to drawing style"""
    try:
        # Check if it's multipart form data or JSON
        content_type = request.headers.get('content-type', '')
        
        if 'multipart/form-data' in content_type:
            # Handle file upload
            form_data = await request.form()
            uploaded_file = form_data.get('image')
            prompt = form_data.get('prompt', 'converted_image')
            
            if not uploaded_file:
                return JSONResponse({
                    "result_status": 400, 
                    "result_data": "No image file provided"
                })
            
            # Save uploaded file
            filename = prompt_to_filename(prompt)
            input_path = save_uploaded_file(await uploaded_file.read(), filename)
            
        else:
            # Handle JSON request
            req_data = await request.json()
            print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [convert] req_data > {req_data}')
            
            if req_data.get("method") == "status":
                return JSONResponse({"result_status": 200, "result_data": "ok"})
            
            # Get image path from request
            input_path = req_data.get("image_path")
            prompt = req_data.get("prompt", "converted_image")
            
            if not input_path:
                return JSONResponse({
                    "result_status": 400, 
                    "result_data": "No image path provided"
                })
        
        # Generate output filename
        output_filename = prompt_to_filename(prompt + "_drawing")
        output_path = f'./images/{output_filename}'
        
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [convert] input_path: {input_path}')
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [convert] output_path: {output_path}')
        
        # Convert image
        result = convert_image_to_drawing(input_path, output_path)
        
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [convert] result: {result}')
        
        if result["status"] == "success":
            return JSONResponse({
                "result_status": 200, 
                "result_data": {
                    "output_path": output_filename,
                    "processing_time": result["processing_time"],
                    "status": "success"
                }
            })
        else:
            return JSONResponse({
                "result_status": 500, 
                "result_data": result["error"]
            })
            
    except Exception as e:
        error_msg = f"Processing error: {str(e)}"
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [convert] error: {error_msg}')
        return JSONResponse({
            "result_status": 500, 
            "result_data": error_msg
        })

@app.post("/simple_convert")
async def simple_convert(request: Request):
    """Simple conversion endpoint similar to your generate endpoint"""
    try:
        req_data = await request.json()
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [simple_convert] req_data > {req_data}')
        
        if req_data.get("method") == "status":
            return JSONResponse({"result_status": 200, "result_data": "ok"})
        
        if req_data.get("method") == "convert_image":
            print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [simple_convert] converting image...')
            
            image_path = req_data.get("image_path", "")
            prompt = req_data.get("prompt", "converted")
            
            if not image_path:
                return JSONResponse({
                    "result_status": 400, 
                    "result_data": "No image path provided"
                })
            
            output_filename = prompt_to_filename(prompt)
            output_path = f'./images/{output_filename}'
            
            result = convert_image_to_drawing(image_path, output_path)
            
            return JSONResponse({
                "result_status": 200, 
                "result_data": result
            })
            
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [simple_convert] error: {e}')
        return JSONResponse({
            "result_status": 500, 
            "result_data": str(e)
        })

if __name__ == "__main__":
    # Create necessary directories
    os.makedirs('./images', exist_ok=True)
    os.makedirs('./logs', exist_ok=True)
    
    print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] Starting Image to Drawing server...')
    
    uvicorn.run(
        app, 
        host=os.getenv("IMAGE_IP", "0.0.0.0"), 
        port=int(os.getenv("IMAGE_PORT", 7860))
    )