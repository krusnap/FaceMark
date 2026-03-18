# attendance_system.py (Corrected and Final Version)

import cv2
import insightface
import numpy as np
import os
import csv
from datetime import datetime, date, timedelta
import faiss
import pandas as pd
import sys
import logging
import pygame
from screeninfo import get_monitors
from PIL import Image, ImageDraw, ImageFont

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def get_resource_path(relative_path):
    """ Get absolute path to resource, works for dev and for PyInstaller """
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_path, relative_path)

class AttendanceSystem:
    def __init__(self):
        pygame.mixer.init()

        self.SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
        self.DATA_DIR = r"E:\Projects\EPC attendance\Employee Data\data"
        self.EMPLOYEE_FACES_CSV = os.path.join(self.DATA_DIR, "employee_faces.csv")
        self.MONTHLY_ATTENDANCE_DIR = os.path.join(self.DATA_DIR, "monthly_attendance_reports")
        self.SOUND_FILE_PATH = get_resource_path(os.path.join("sounds", "sound.mp3"))

        self.FACE_RECOGNITION_TOLERANCE = 0.5
        self.COOLDOWN_SECONDS = 10
        self.SHORT_COOLDOWN_SECONDS = 2
        self.MESSAGE_DISPLAY_DURATION_SECONDS = 5
        self.CLOCK_IN_WINDOW_MINUTES = 30
        self.CLOCK_OUT_MIN_DURATION_MINUTES = 30

        self.SHIFT_TIMES = {
            "Morning Shift (07:00-15:00)": datetime.strptime("07:00:00", "%H:%M:%S").time(),
            "Afternoon Shift (15:00-23:00)": datetime.strptime("15:00:00", "%H:%M:%S").time(),
            "Night Shift (23:00-07:00)": datetime.strptime("23:00:00", "%H:%M:%S").time(),
            "General Day Shift (09:00-17:30)": datetime.strptime("09:00:00", "%H:%M:%S").time(),
            "Long Day Shift (07:00-19:00)": datetime.strptime("07:00:00", "%H:%M:%S").time(),
            "Long Night Shift (19:00-07:00)": datetime.strptime("19:00:00", "%H:%M:%S").time(),
        }

        try:
            monitor = get_monitors()[0]
            self.SCREEN_WIDTH, self.SCREEN_HEIGHT = monitor.width, monitor.height
        except Exception:
            self.SCREEN_WIDTH, self.SCREEN_HEIGHT = 1280, 720
            
        self.BASE_FONT_SCALE = 2.0
        
        self.message_lines = []
        self.message_until = datetime.now()
        self.is_in_cooldown = False
        self.cooldown_until = None
        self.cooldown_message_lines = []
        self.show_cooldown_timer = True
        
        self.show_welcome_screen = True
        self.welcome_screen_duration = 5
        self.welcome_start_time = datetime.now()

        self._initialize_insightface_model()
        os.makedirs(self.DATA_DIR, exist_ok=True)
        os.makedirs(self.MONTHLY_ATTENDANCE_DIR, exist_ok=True)
        self.known_face_data, self.faiss_index = self._load_known_faces()

    def _play_sound(self):
        if os.path.exists(self.SOUND_FILE_PATH):
            try:
                pygame.mixer.music.load(self.SOUND_FILE_PATH)
                pygame.mixer.music.play()
            except Exception as e:
                logging.error(f"Could not play sound: {e}")

    def _initialize_insightface_model(self):
        try:
            logging.info("Initializing InsightFace model...")
            self.face_app = insightface.app.FaceAnalysis(providers=['CPUExecutionProvider'])
            self.face_app.prepare(ctx_id=0, det_size=(640, 640))
            logging.info("InsightFace model initialized successfully.")
        except Exception as e:
            logging.error(f"Error initializing InsightFace model: {e}. Check your installation.")
            sys.exit(1)

    def _load_known_faces(self):
        if not os.path.exists(self.EMPLOYEE_FACES_CSV): return {}, None
        encodings, data = [], {}
        with open(self.EMPLOYEE_FACES_CSV, 'r') as file:
            reader = csv.DictReader(file)
            for i, row in enumerate(reader):
                encodings.append(np.array(row['face_encoding'].split(','), dtype=np.float32))
                data[i] = {'id': row['employee_id'], 'name': row['name'], 'workstation': row['workstation']}

        if not encodings: return {}, None
        
        encodings_np = np.array(encodings)
        faiss.normalize_L2(encodings_np)

        index = faiss.IndexFlatIP(encodings_np.shape[1])
        index.add(encodings_np)
        logging.info(f"Loaded {len(encodings)} known faces into Faiss index.")
        return data, index

    def get_nominal_shift(self, dt):
        min_abs_diff, closest_shift_name = float('inf'), "Unassigned Shift"
        current_time = dt.time()
        
        # For morning hours (before 12:00), only consider current day shifts
        # For afternoon/evening hours (12:00 and after), consider both current and previous day
        if current_time.hour < 12:
            # Morning shifts - only check current day
            for shift_name, shift_start_time in self.SHIFT_TIMES.items():
                if shift_start_time.hour < 12:  # Only morning shifts
                    shift_dt = datetime.combine(dt.date(), shift_start_time)
                    abs_diff = abs((dt - shift_dt).total_seconds())
                    if abs_diff < min_abs_diff:
                        min_abs_diff, closest_shift_name = abs_diff, shift_name
        else:
            # Afternoon/Evening/Night shifts - check both current and previous day
            for day_offset in [0, -1]:
                current_date = dt.date() + timedelta(days=day_offset)
                for shift_name, shift_start_time in self.SHIFT_TIMES.items():
                    if shift_start_time.hour >= 12:  # Only afternoon/evening/night shifts
                        shift_dt = datetime.combine(current_date, shift_start_time)
                        abs_diff = abs((dt - shift_dt).total_seconds())
                        if abs_diff < min_abs_diff:
                            min_abs_diff, closest_shift_name = abs_diff, shift_name
        
        return closest_shift_name

    def is_within_clock_in_window(self, current_dt, shift_name):
        if shift_name not in self.SHIFT_TIMES: return False, "Invalid Shift"
        
        shift_start_time = self.SHIFT_TIMES[shift_name]
        current_time = current_dt.time()
        
        # For shifts that start early in the day (like 7:00, 9:00), use current date
        # For shifts that start late in the day (like 15:00, 19:00, 23:00), check both dates
        if shift_start_time.hour < 12:  # Morning shifts (7:00, 9:00)
            shift_dt = datetime.combine(current_dt.date(), shift_start_time)
        else:  # Afternoon/Evening/Night shifts
            shift_dt_today = datetime.combine(current_dt.date(), shift_start_time)
            shift_dt_yesterday = datetime.combine(current_dt.date() - timedelta(days=1), shift_start_time)
            
            # Choose the closer shift start time
            if abs((current_dt - shift_dt_today).total_seconds()) < abs((current_dt - shift_dt_yesterday).total_seconds()):
                shift_dt = shift_dt_today
            else:
                shift_dt = shift_dt_yesterday
        
        # Calculate the clock-in window (30 minutes before and after shift start)
        window_start = shift_dt - timedelta(minutes=self.CLOCK_IN_WINDOW_MINUTES)
        window_end = shift_dt + timedelta(minutes=self.CLOCK_IN_WINDOW_MINUTES)
        
        # Check if current time is within the window
        if window_start <= current_dt <= window_end:
            return True, "On Time"
        elif current_dt < window_start:
            return False, "Too Early"
        else:
            return False, "Too Late"

    def calculate_working_hours(self, punch_in_str, punch_out_str):
        try:
            if not punch_out_str or pd.isna(punch_out_str): return ""
            time_format = "%H:%M:%S"
            punch_in, punch_out = datetime.strptime(punch_in_str, time_format), datetime.strptime(punch_out_str, time_format)
            if punch_out < punch_in: punch_out += timedelta(days=1)
            return str(punch_out - punch_in).split('.')[0]
        except: return "N/A"

    def log_attendance(self, emp_id, name, workstation, shift, is_in_window, window_status):
        now = datetime.now()
        date_str, time_str = now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")
        report_path = os.path.join(self.MONTHLY_ATTENDANCE_DIR, f"attendance_report_{now.strftime('%Y-%m')}.xlsx")
        cols = ['emp id', 'emp name', 'date', 'shift', 'punch in', 'punch out', 'working hours', 'workstation']
        dtype_spec = {col: str for col in cols}
        try:
            df = pd.read_excel(report_path, dtype=dtype_spec) if os.path.exists(report_path) else pd.DataFrame(columns=cols).astype(dtype_spec)
        except Exception as e:
            logging.error(f"Could not read excel file: {e}. Creating a new one.")
            df = pd.DataFrame(columns=cols).astype(dtype_spec)
        for col in cols:
            if col not in df.columns: df[col] = pd.Series(dtype='object')
        df = df.astype(dtype_spec)
        record = df[(df['emp id'] == str(emp_id)) & (df['date'] == date_str)]
        if record.empty:
            if is_in_window:
                df = pd.concat([df, pd.DataFrame([{'emp id': str(emp_id), 'emp name': name, 'date': date_str, 'shift': shift, 'punch in': time_str, 'punch out': '', 'working hours': '', 'workstation': workstation}])], ignore_index=True)
                self._play_sound(); df.to_excel(report_path, index=False)
                return {"status": "cooldown", "lines": [f"Welcome, {name}!", "Punch-in successful."], "cooldown_until": now + timedelta(seconds=self.COOLDOWN_SECONDS), "show_timer": True}
            else:
                return {"status": "cooldown", "lines": [f"Hello, {name}!", f"Cannot Clock In: {window_status}."], "cooldown_until": now + timedelta(seconds=self.SHORT_COOLDOWN_SECONDS), "show_timer": True}
        else:
            idx = record.index[0]
            if not str(record.at[idx, 'punch out']).strip() or str(record.at[idx, 'punch out']).lower() == 'nan':
                if now - datetime.strptime(f"{record.at[idx, 'date']} {record.at[idx, 'punch in']}", "%Y-%m-%d %H:%M:%S") < timedelta(minutes=self.CLOCK_OUT_MIN_DURATION_MINUTES):
                    return {"status": "cooldown", "lines": [f"Hello, {name}!", "Too early to punch out."], "cooldown_until": now + timedelta(seconds=2), "show_timer": False}
                df.at[idx, 'punch out'], df.at[idx, 'working hours'] = time_str, self.calculate_working_hours(df.at[idx, 'punch in'], time_str)
                self._play_sound(); df.to_excel(report_path, index=False)
                return {"status": "cooldown", "lines": [f"Goodbye, {name}!", "Get home safely!"], "cooldown_until": now + timedelta(seconds=self.COOLDOWN_SECONDS), "show_timer": True}
            else:
                return {"status": "cooldown", "lines": [f"Hello, {name}!", "Attendance already marked for today."], "cooldown_until": now + timedelta(seconds=self.SHORT_COOLDOWN_SECONDS), "show_timer": True}

    def draw_message(self, frame, lines):
        if not lines: return
        message = " ".join(lines).lower()
        if any(word in message for word in ['welcome', 'goodbye', 'successful']):
            emoji, bg_color, border_color, text_color = "🎉", (34, 139, 34), (0, 255, 0), (255, 255, 255)
        elif any(word in message for word in ["unknown", "error", "early"]):
            emoji, bg_color, border_color, text_color = "🚫", (139, 0, 0), (255, 0, 0), (255, 255, 255)
        else:
            emoji, bg_color, border_color, text_color = "⚠️", (255, 165, 0), (255, 255, 0), (0, 0, 0)

        lines = [f"{emoji} {lines[0]}"] + lines[1:]
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        draw = ImageDraw.Draw(pil_image)
        font_size = int(self.BASE_FONT_SCALE * (frame.shape[1] / 1920.0) * 35)
        font = None
        for font_path in ["C:/Windows/Fonts/seguiemj.ttf", "C:/Windows/Fonts/arial.ttf"]:
            try:
                font = ImageFont.truetype(font_path, font_size); break
            except: continue
        if font is None: font = ImageFont.load_default()
        
        line_spacing = int(font_size * 0.4)
        padding = int(font_size * 0.8)
        text_sizes = [draw.textbbox((0, 0), line, font=font)[2:4] for line in lines]
        max_text_width = max(size[0] for size in text_sizes)
        total_text_height = sum(size[1] for size in text_sizes) + line_spacing * (len(lines) - 1)
        rect_width = max_text_width + padding * 2
        rect_height = total_text_height + padding * 2
        rect_x = (frame.shape[1] - rect_width) // 2
        rect_y = int(frame.shape[0] * 0.15) - text_sizes[0][1] - padding
        
        draw.rectangle([rect_x, rect_y, rect_x + rect_width, rect_y + rect_height], fill=bg_color)
        y = rect_y + padding
        for i, line in enumerate(lines):
            x = rect_x + (rect_width - text_sizes[i][0]) // 2
            draw.text((x + 2, y + 2), line, fill=(0, 0, 0), font=font)
            draw.text((x, y), line, fill=text_color, font=font)
            y += text_sizes[i][1] + line_spacing
            
        frame_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        frame[:] = frame_bgr[:]

    def draw_welcome_screen(self, frame):
        height, width = frame.shape[:2]
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        draw = ImageDraw.Draw(pil_image)
        title_font_size = int(self.BASE_FONT_SCALE * (frame.shape[1] / 1920.0) * 50)
        subtitle_font_size = int(self.BASE_FONT_SCALE * (frame.shape[1] / 1920.0) * 25)
        title_font, subtitle_font = ImageFont.load_default(), ImageFont.load_default()
        for font_path in ["C:/Windows/Fonts/seguiemj.ttf", "C:/Windows/Fonts/arial.ttf"]:
            try:
                title_font = ImageFont.truetype(font_path, title_font_size)
                subtitle_font = ImageFont.truetype(font_path, subtitle_font_size)
                break
            except: continue
        
        draw.rectangle([0, 0, width, height], fill=(20, 20, 20))
        title = "👋 Welcome to Face Attendance System"
        title_bbox = draw.textbbox((0, 0), title, font=title_font)
        title_x = (width - (title_bbox[2] - title_bbox[0])) // 2
        title_y = height // 3 - (title_bbox[3] - title_bbox[1]) // 2
        draw.text((title_x, title_y), title, fill=(255, 255, 255), font=title_font)
        
        subtitle = "Please position your face in the center of the screen"
        subtitle_bbox = draw.textbbox((0, 0), subtitle, font=subtitle_font)
        subtitle_x = (width - (subtitle_bbox[2] - subtitle_bbox[0])) // 2
        subtitle_y = title_y + (title_bbox[3] - title_bbox[1]) + 30
        draw.text((subtitle_x, subtitle_y), subtitle, fill=(200, 200, 200), font=subtitle_font)
        frame_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        frame[:] = frame_bgr[:]

    # V-- THIS IS THE MISSING METHOD --V
    def run(self):
        video_capture = cv2.VideoCapture(0)
        if not video_capture.isOpened():
            logging.error("Cannot open camera.")
            return
            
        cv2.namedWindow('Video', cv2.WINDOW_NORMAL)
        cv2.setWindowProperty('Video', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        while True:
            ret, frame = video_capture.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            display_frame = cv2.resize(frame, (self.SCREEN_WIDTH, self.SCREEN_HEIGHT))
            now = datetime.now()

            if self.show_welcome_screen:
                if (now - self.welcome_start_time).total_seconds() < self.welcome_screen_duration:
                    self.draw_welcome_screen(display_frame)
                else:
                    self.show_welcome_screen = False
            elif self.is_in_cooldown:
                if now < self.cooldown_until:
                    if self.show_cooldown_timer:
                        remaining = int((self.cooldown_until - now).total_seconds() + 1)
                        countdown_str = f"Please wait: {remaining // 60:02d}:{remaining % 60:02d}"
                        self.draw_message(display_frame, self.cooldown_message_lines + [countdown_str])
                    else:
                        self.draw_message(display_frame, self.cooldown_message_lines)
                else:
                    self.is_in_cooldown = False
            elif now < self.message_until:
                self.draw_message(display_frame, self.message_lines)
            else:
                if not self.faiss_index:
                   self.draw_message(display_frame, ["No enrolled faces found."])
                else:
                    faces = self.face_app.get(frame)
                    if not faces:
                        self.draw_message(display_frame, ["Please position your face."])
                    else:
                        largest_face = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]), reverse=True)[0]
                        query_embedding = largest_face.normed_embedding.astype('float32').reshape(1, -1)
                        faiss.normalize_L2(query_embedding)
                        similarities, indices = self.faiss_index.search(query_embedding, 1)
                        
                        if similarities[0][0] > self.FACE_RECOGNITION_TOLERANCE:
                            emp_data = self.known_face_data[indices[0][0]]
                            nominal_shift = self.get_nominal_shift(now)
                            is_in_window, status = self.is_within_clock_in_window(now, nominal_shift)
                            result = self.log_attendance(emp_data['id'], emp_data['name'], emp_data['workstation'], nominal_shift, is_in_window, status)
                            if result.get("status") == "cooldown":
                                self.is_in_cooldown, self.cooldown_until, self.cooldown_message_lines, self.show_cooldown_timer = True, result["cooldown_until"], result["lines"], result.get("show_timer", True)
                        else:
                            self.is_in_cooldown, self.cooldown_until, self.cooldown_message_lines, self.show_cooldown_timer = True, now + timedelta(seconds=self.SHORT_COOLDOWN_SECONDS), ["Unknown User."], True

            cv2.imshow('Video', display_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
        
        video_capture.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = AttendanceSystem()
    app.run()