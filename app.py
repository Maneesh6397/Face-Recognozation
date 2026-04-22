import gradio as gr
import os
import csv
import time
from datetime import datetime
from PIL import Image
import numpy as np
from utils import verify_identity, load_registered_faces

# Configuration
registration_dir = "registered_users"
log_file = "attendance_log.csv"
os.makedirs(registration_dir, exist_ok=True)

# Dictionary to prevent duplicate logs for the same person within a short time
last_seen_cache = {}
LOG_COOLDOWN_SECONDS = 1800  # 30 minutes cooldown

# Initial load of existing users
load_registered_faces(registration_dir)

def log_attendance(name):
    """Saves the name, date, and timestamp to a CSV file."""
    current_time_raw = time.time()
    
    # Check if we should log this person again (Cooldown)
    if name in last_seen_cache:
        if current_time_raw - last_seen_cache[name] < LOG_COOLDOWN_SECONDS:
            return 

    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%I:%M:%S %p")
    
    file_exists = os.path.isfile(log_file)
    
    try:
        with open(log_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            # Write header only if the file is new
            if not file_exists:
                writer.writerow(["Employee Name", "Date", "Time (AM/PM)", "Status"])
            
            # Explicitly write all columns to ensure date/time are saved
            writer.writerow([name, date_str, time_str, "Present"])
            print(f"✅ Logged: {name} at {time_str} on {date_str}")
        
        last_seen_cache[name] = current_time_raw
    except Exception as e:
        print(f"Logging Error: {e}")

def register_user(name, image):
    clean_name = name.strip()
    if image is None or not clean_name:
        return "❌ Error: Please provide both a Name and a Photo."
    
    try:
        user_path = os.path.join(registration_dir, clean_name)
        os.makedirs(user_path, exist_ok=True)
        img_obj = Image.fromarray(image.astype("uint8"))
        file_count = len(os.listdir(user_path))
        save_path = os.path.join(user_path, f"{clean_name}_{file_count}.jpg")
        img_obj.save(save_path)
        load_registered_faces(registration_dir)
        return f"✅ Staff Member '{clean_name}' Registered."
    except Exception as e:
        return f"❌ System Error: {str(e)}"

def process_frame(frame):
    if frame is None:
        return "<div style='font-size: 18px; color: gray;'>Waiting for feed...</div>"

    result_str = verify_identity(frame, registration_dir)
    now_display = datetime.now().strftime("%I:%M:%S %p") 
    date_today = datetime.now().strftime("%Y-%m-%d")

    if "✅ Match:" in result_str:
        user_name = result_str.split("Match: ")[1].split(" (Similarity")[0]
        log_attendance(user_name) 
        status_color = "#2ecc71"
        status_text = f"AUTHORIZED: {user_name}"
    else:
        status_color = "#e74c3c"
        status_text = "UNKNOWN"

    return f"""
    <div style='background-color: #1a1a1a; padding: 20px; border-radius: 12px; border-left: 8px solid {status_color}; color: white; font-family: sans-serif;'>
        <h3 style='color: {status_color}; margin: 0;'>{status_text}</h3>
        <p style='font-size: 14px; color: #aaa; margin: 5px 0 15px 0;'>Organization Security Active</p>
        <hr style='border: 0.1px solid #333;'>
        <div style='margin-top: 15px;'>
            <label style='color: #888; font-size: 12px;'>TIME DETECTED</label>
            <p style='font-size: 32px; font-weight: bold; margin: 0;'>{now_display}</p>
            <p style='font-size: 16px; margin: 0;'>{date_today}</p>
        </div>
    </div>
    """

# Interface setup
with gr.Blocks(title="Staff Attendance System") as demo:
    gr.Markdown("# Smart Face Recognition")

    with gr.Tab("🔍 Security Monitoring"):
        with gr.Row():
            camera_feed = gr.Image(label="Live Camera", streaming=True, sources=["webcam"], scale=4, height=600)
            with gr.Column(scale=1):
                security_info = gr.HTML(value="<div style='font-size: 18px;'>Standby...</div>")

        camera_feed.stream(fn=process_frame, inputs=camera_feed, outputs=security_info, show_progress="hidden")

    with gr.Tab("👤 Staff Registration"):
        with gr.Row():
            with gr.Column():
                input_name = gr.Textbox(label="Staff Name")
                input_img = gr.Image(label="Capture Face", sources=["webcam"])
                btn_reg = gr.Button("Register", variant="primary")
            with gr.Column():
                output_log = gr.Textbox(label="Status", interactive=False)
        
        btn_reg.click(fn=register_user, inputs=[input_name, input_img], outputs=output_log)

if __name__ == "__main__":
    # Theme is passed here to avoid Gradio 6.0 UserWarnings
    demo.launch(theme=gr.themes.Soft())