import tkinter as tk
import threading

# Import the core logic
from enroll_faces import main as enroll_faces_main
from attendance_system import AttendanceSystem

class LauncherGUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title('Face Recognition Attendance System Launcher')
        self.root.geometry('400x250')
        self.root.resizable(False, False)
        self.root.eval('tk::PlaceWindow . center')
        self.create_widgets()

    def create_widgets(self):
        title_label = tk.Label(self.root, text='Face Recognition Attendance System', font=('Arial', 16, 'bold'))
        title_label.pack(pady=20)

        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=20)

        enroll_btn = tk.Button(button_frame, text='Enroll Faces', width=25, height=2,
                               command=self.run_enroll_faces, bg='#4CAF50', fg='white', font=('Arial', 12))
        enroll_btn.pack(pady=10)

        attendance_btn = tk.Button(button_frame, text='Start Attendance System', width=25, height=2,
                                   command=self.run_attendance_system, bg='#2196F3', fg='white', font=('Arial', 12))
        attendance_btn.pack(pady=10)

    def run_enroll_faces(self):
        def run():
            print("Enroll Faces button clicked")
            enroll_faces_main()
        threading.Thread(target=run, daemon=True).start()

    def run_attendance_system(self):
        def run():
            print("Start Attendance button clicked")
            app = AttendanceSystem()
            app.run()
        threading.Thread(target=run, daemon=True).start()

    def run(self):
        self.root.mainloop()

if __name__ == "__main__":
    app = LauncherGUI()
    app.run()
