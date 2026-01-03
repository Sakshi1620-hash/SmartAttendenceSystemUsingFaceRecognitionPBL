# frontend/main.py
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import threading
from datetime import date
import os
import customtkinter as ctk
from tkinter import messagebox, scrolledtext, Text, Scrollbar, VERTICAL, RIGHT, Y, LEFT, BOTH
import cv2
import numpy as np
from PIL import Image, ImageTk
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# backend functions
from backend.register_student import register_student, ensure_rgb_uint8
from backend.recognize_face import recognize
from backend.db_config import get_connection

# reports (these should return pandas DataFrame)
from frontend.reports import attendance_report, daily_report, summary_report

# voice module (stub if missing)
try:
    from nlp_module.nlp_module import listen_command, speak
except Exception:
    def listen_command(): return None
    def speak(msg): pass

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

PRIMARY_COLOR = "#007ACC"
ACCENT_COLOR = "#00A99D"
TEXT_COLOR = "#FFFFFF"

latest_frame = None  # global preview frame holder

def create_info_card(parent, title, initial_value, icon, bg_color, clickable_callback=None):
    """
    Returns (card_frame, value_label) so caller can update value_label later.
    If clickable_callback is provided, clicking the card (or inner labels) will call it.
    """
    card = ctk.CTkFrame(parent, fg_color=bg_color, corner_radius=12, height=110)
    card.pack_propagate(False)
    icon_lbl = ctk.CTkLabel(card, text=icon, font=("Segoe UI", 30, "bold"), text_color=TEXT_COLOR)
    icon_lbl.pack(pady=(8, 0))
    title_lbl = ctk.CTkLabel(card, text=title, font=("Segoe UI", 12, "bold"), text_color=TEXT_COLOR)
    title_lbl.pack()
    value_lbl = ctk.CTkLabel(card, text=initial_value, font=("Segoe UI", 12), text_color=TEXT_COLOR)
    value_lbl.pack()
    if clickable_callback:
        # bind both frame and labels
        for w in (card, icon_lbl, title_lbl, value_lbl):
            try:
                w.bind("<Button-1>", lambda e: clickable_callback())
            except Exception:
                pass
    return card, value_lbl


class MainApp:
    # ---------------- CAMERA / ATTENDANCE METHODS ----------------
    def start_attendance(self):
        """Start attendance camera mode"""
        self._start_camera_thread(mode="attendance")
        self.log("Attendance mode started.")

    def _start_camera_thread(self, mode="register"):
        if self.camera_running:
            self._stop_camera()
            if self.camera_thread and self.camera_thread.is_alive():
                self.camera_thread.join(0.1)

        self.camera_running = True
        self.camera_mode = mode
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            messagebox.showerror("Camera Error", "Could not open camera.")
            self.camera_running = False
            return

        # attendance set (persist only for session)
        self.attendance_session_marked = set()

        def camera_loop():
            global latest_frame
            try:
                while self.camera_running:
                    ret, frame = self.cap.read()
                    if not ret or frame is None:
                        cv2.waitKey(10)
                        continue

                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
                    latest_frame = rgb

                    if self.camera_mode == "attendance":
                        # recognize faces and mark attendance
                        face_data = recognize(
                            rgb,
                            from_gui=True,
                            log_callback=self.log,
                            session_marked=self.attendance_session_marked,
                            update_ui_callback=lambda: self.root.after(0, self.update_today_present_and_rate)
                        )

                        for top, right, bottom, left, name, color in face_data:
                            cv2.rectangle(rgb, (left, top), (right, bottom), color, 2)
                            cv2.putText(rgb, name, (left, top - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


                    preview_img = Image.fromarray(rgb).resize((640, 420))
                    imgtk = ImageTk.PhotoImage(preview_img)
                    widget = self.attendance_preview if self.camera_mode == "attendance" else self.preview_label
                    widget.after(0, lambda w=widget, i=imgtk: self._update_preview_widget(w, i))

                    cv2.waitKey(10)
            finally:
                if self.cap:
                    try: self.cap.release()
                    except Exception: pass
                self.cap = None
                self.camera_running = False
                self.camera_mode = None
                self.log("Camera loop ended.")

        self.camera_thread = threading.Thread(target=camera_loop, daemon=True)
        self.camera_thread.start()
        self.log(f"Camera started ({mode}).")

    def _stop_camera(self):
        self.camera_running = False
        if hasattr(self, 'cap') and self.cap:
            try: self.cap.release()
            except Exception: pass
        self.cap = None
        self.camera_mode = None
        self.log("Camera stopped.")

    def _update_preview_widget(self, widget, imgtk):
        widget.imgtk = imgtk
        widget.configure(image=imgtk)

    # ---------------- REGISTRATION METHODS ----------------
    def start_register_camera(self):
        self._start_camera_thread(mode="register")
        
        if self.capture_btn is None:
            self.capture_btn = ctk.CTkButton(
                self.register_page,
                text="📸 Capture Face",
                width=320,
                fg_color=ACCENT_COLOR,
                command=self.capture_face
            )
            self.capture_btn.pack(pady=6)
        else:
            self.capture_btn.pack(pady=6)

    def capture_face(self):
        global latest_frame
        name = self.entry_name.get().strip()
        roll = self.entry_roll.get().strip()
        email = self.entry_email.get().strip()

        if not (name and roll and email):
            messagebox.showwarning("Input Error", "All fields are required!")
            return
        if latest_frame is None:
            messagebox.showerror("Camera Error", "No camera frame available! Start camera first.")
            return

        frame_to_use = latest_frame.copy()
        try:
            frame_to_use = ensure_rgb_uint8(frame_to_use)
        except Exception as e:
            messagebox.showerror("Frame Error", f"Captured frame invalid: {e}")
            self.log(f"Captured frame invalid: {e}")
            return

        def reg_worker(nm, rl, em, frm):
            try:
                status = register_student(nm, rl, em, frm, from_gui=True, log_callback=self.log)

                def gui_update():
                    if status == "success":
                        self.log(f"Registered: {nm} ({rl})")
                        messagebox.showinfo("Success", f"Student {nm} registered.")
                        self.entry_name.delete(0, "end")
                        self.entry_roll.delete(0, "end")
                        self.entry_email.delete(0, "end")
                        # refresh registered count from DB
                        self.update_registered_students()
                    elif status == "duplicate":
                        messagebox.showwarning("Duplicate", "Face already registered!")
                    elif status == "no_face":
                        messagebox.showwarning("No Face", "No face detected!")
                    else:
                        messagebox.showerror("Error", f"Registration failed: {status}")

                self.root.after(0, gui_update)
            except Exception as e:
                self.log(f"Registration thread error: {e}")

        threading.Thread(target=reg_worker, args=(name, roll, email, frame_to_use), daemon=True).start()

    # ---------------- LOG METHODS ----------------
    def _init_log_panel(self):
        log_frame = ctk.CTkFrame(self.pages, fg_color="#1f1f1f", corner_radius=8)
        log_frame.pack(fill="x", padx=12, pady=(6, 12))
        self.log_widget = scrolledtext.ScrolledText(
            log_frame, 
            height=6, 
            bg="#1f1f1f", 
            fg="#e6e6e6", 
            font=("Segoe UI", 12)  # increased font size
        )
        self.log_widget.pack(fill="x", padx=8, pady=6)
        self.log_widget.configure(state="disabled")


    def log(self, message):
        print(message)
        def append():
            self.log_widget.configure(state="normal")
            self.log_widget.insert("end", message + "\n")
            self.log_widget.see("end")
            self.log_widget.configure(state="disabled")
        self.root.after(0, append)

    # ---------------- VOICE ----------------
    def start_voice_thread(self):
        def voice_loop():
            try:
                while True:
                    command = listen_command()
                    if command:
                        speak(f"You said: {command}")
            except Exception as e:
                self.log(f"Voice error: {e}")
        threading.Thread(target=voice_loop, daemon=True).start()
        self.log("Voice thread started.")

    # ---------------- REPORTS ----------------
    def generate_full_report(self):
        """Generate and display the full attendance report and enable export."""
        try:
            df = attendance_report()  # should return a pandas DataFrame
            if df is None or df.empty:
                self.log("Full report: No data found.")
            self.display_report_on_dashboard(df)
        except Exception as e:
            self.log(f"Report error (full): {e}")

    def generate_today_report(self):
        """Generate and display today's attendance report."""
        try:
            df = daily_report()  # should return a pandas DataFrame
            if df is None or df.empty:
                self.log("Today's report: No data found.")
            self.display_report_on_dashboard(df)
        except Exception as e:
            self.log(f"Report error (today): {e}")

    def generate_summary_report(self):
        """Generate and display summary report (present/absent counts)."""
        try:
            df = summary_report()  # should return a pandas DataFrame
            if df is None or df.empty:
                self.log("Summary report: No data found.")
            self.display_report_on_dashboard(df)
        except Exception as e:
            self.log(f"Report error (summary): {e}")

    def export_displayed_report_to_excel(self):
        """Export last displayed DataFrame (if any) to an Excel file."""
        if getattr(self, "last_displayed_df", None) is None or self.last_displayed_df.empty:
            messagebox.showinfo("Export", "No report loaded to export.")
            return
        filename = f"attendance_report_{date.today().isoformat()}.xlsx"
        try:
            self.last_displayed_df.to_excel(filename, index=False)
            messagebox.showinfo("Export", f"Report exported: {os.path.abspath(filename)}")
            self.log(f"Exported report to {filename}")
        except Exception as e:
            messagebox.showerror("Export Error", f"Failed to export: {e}")
            self.log(f"Export failed: {e}")

    def display_report_on_dashboard(self, df):
        """
        Display a pandas DataFrame in a dedicated report display frame.
        This frame can show text tables or charts (matplotlib canvas).
        """
        # clear report display area
        for child in self.report_display_frame.winfo_children():
            child.destroy()

        self.last_displayed_df = df  # keep for export

        if df is None or df.empty:
            t = Text(self.report_display_frame, bg="#1f1f1f", fg="#e6e6e6", height=10)
            t.insert("1.0", "No data available.\n")
            t.configure(state="disabled")
            t.pack(fill="both", expand=True)
            return

       # Build a text table (tab-separated) and show in a Text with scrollbar
        text = Text(
            self.report_display_frame, 
            bg="#1f1f1f", 
            fg="#e6e6e6", 
            font=("Segoe UI", 12)  # increased font size
        )
        sb = Scrollbar(self.report_display_frame, orient=VERTICAL, command=text.yview)
        text.configure(yscrollcommand=sb.set)
        sb.pack(side=RIGHT, fill=Y)
        text.pack(side=LEFT, fill=BOTH, expand=True)


        # Header
        header = "\t".join(df.columns) + "\n"
        text.insert("end", header)
        # Rows
        for _, row in df.iterrows():
            line = "\t".join(str(row.get(col, "")) for col in df.columns) + "\n"
            text.insert("end", line)

        text.configure(state="disabled")
        self.log(f"Displayed {len(df)} rows in the dashboard report.")

    # ---------------- ATTENDANCE STAT LABELS ----------------
    def update_registered_students(self):
        """Query DB and update registered students label."""
        try:
            db = get_connection()
            df = pd.read_sql("SELECT COUNT(*) AS total FROM students", db)
            total = int(df['total'].iloc[0]) if not df.empty else 0
            self.registered_count_label.configure(text=str(total))
            self.log(f"Total registered students: {total}")
        except Exception as e:
            self.log(f"Error fetching total students: {e}")
            # keep previous value unchanged on failure

    # put this helper inside class MainApp
    def get_attendance_counts(self):
        """
        Return (present_count, absent_count, total_students) for today,
        using the DB as the single source of truth.
        """
        try:
            db = get_connection()
            today = date.today().isoformat()

            # count distinct students marked Present today
            df_present = pd.read_sql(
                "SELECT COUNT(DISTINCT student_id) AS present FROM attendance WHERE date=%s AND status='Present'",
                db, params=[today]
            )
            present = int(df_present['present'].iloc[0]) if not df_present.empty else 0

            # total registered students
            df_total = pd.read_sql("SELECT COUNT(*) AS total FROM students", db)
            total = int(df_total['total'].iloc[0]) if not df_total.empty else 0

            db.close()
            absent = max(total - present, 0)
            return present, absent, total
        except Exception as e:
            # on error, return zeros and log
            self.log(f"Error fetching attendance counts: {e}")
            return 0, 0, 0
        
    def get_absent_students(self):
        """
        Returns a list of absent students for today as tuples: (roll_no, name, email)
        """
        try:
            db = get_connection()
            today = date.today().isoformat()
            df_students = pd.read_sql("SELECT id, roll_no, name, email FROM students", db)
            df_present = pd.read_sql(
                "SELECT student_id FROM attendance WHERE date=%s AND status='Present'",
                db, params=[today]
            )
            present_ids = set(df_present['student_id'].tolist())
            df_absent = df_students[~df_students['id'].isin(present_ids)]
            db.close()
            return list(df_absent[['roll_no', 'name', 'email']].itertuples(index=False, name=None))
        except Exception as e:
            self.log(f"Error fetching absent students: {e}")
            return []


    def update_today_present_and_rate(self):
        """Update Today's Present, Attendance Rate labels and log absent students."""
        try:
            present, absent, total = self.get_attendance_counts()
            self.todays_present_label.configure(text=str(present))
            self.registered_count_label.configure(text=str(total))
            rate = round((present / total) * 100, 2) if total > 0 else 0.0
            self.attendance_rate_label.configure(text=f"{rate}%")
            self.log(f"Today's Present: {present}, Rate: {rate}% (Total: {total})")

            absents = self.get_absent_students()
            if absents:
                self.log("Absent students today:")
                for roll, name, email in absents:
                    self.log(f" - {roll} | {name} | {email}")
            else:
                self.log("No absent students today.")
        except Exception as e:
            self.log(f"Error updating present/rate: {e}")




    # replace existin show_attendance_chart with this
    def show_attendance_chart(self):
        """Draw a Present vs Absent bar chart in the report panel using DB counts."""
        try:
            # fetch latest counts from DB
            present, absent, total = self.get_attendance_counts()

            # clear report display area
            for child in self.report_display_frame.winfo_children():
                child.destroy()

            fig, ax = plt.subplots(figsize=(6, 3.5))
            ax.bar(["Present", "Absent"], [present, absent])
            ax.set_title("Attendance Today")
            ax.set_ylabel("Count")
            ax.set_ylim(0, max(total, 1))           # nice y-scale
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Present", "Absent"])

            # embed into Tk
            canvas = FigureCanvasTkAgg(fig, master=self.report_display_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)

            # cleanup matplotlib figure to avoid memory buildup
            plt.close(fig)

            self.log("Displayed attendance chart in report panel.")
        except Exception as e:
            self.log(f"Error drawing attendance chart: {e}")


    # ---------------- PAGE MANAGEMENT ----------------
    def show_page(self, page_name):
        for page in ("dashboard", "register", "attendance"):
            getattr(self, f"{page}_page").pack_forget()
        getattr(self, f"{page_name}_page").pack(fill="both", expand=True)
        if page_name not in ("register", "attendance"):
            self._stop_camera()

    # ---------------- PAGES ----------------
    def create_dashboard_page(self):
        self.dashboard_page = ctk.CTkFrame(self.pages, fg_color="transparent")
        ctk.CTkLabel(self.dashboard_page, text="Dashboard", font=("Segoe UI", 22, "bold"),
                    text_color=PRIMARY_COLOR).pack(pady=(12, 6), anchor="w")
        
        top_frame = ctk.CTkFrame(self.dashboard_page, fg_color="transparent")
        top_frame.pack(fill="x", padx=12, pady=6)

        card_frame = ctk.CTkFrame(top_frame, fg_color="transparent")
        card_frame.pack(fill="x", padx=6)

        # Info cards (we keep references to their value labels)
        (c1, self.registered_count_label) = create_info_card(card_frame, "Registered Students", "—", "🧑‍🎓", PRIMARY_COLOR)
        (c2, self.todays_present_label) = create_info_card(card_frame, "Today's Present", "—", "✅", ACCENT_COLOR)
        # attendance rate card is clickable to show chart
        (c3, self.attendance_rate_label) = create_info_card(card_frame, "Attendance Rate", "—", "📈", "#E69A8D", clickable_callback=self.show_attendance_chart)

        c1.grid(row=0, column=0, padx=6, sticky="ew")
        c2.grid(row=0, column=1, padx=6, sticky="ew")
        c3.grid(row=0, column=2, padx=6, sticky="ew")
        card_frame.grid_columnconfigure((0,1,2), weight=1)

        # Full Attendance Report Frame (this will host text or charts)
        report_frame = ctk.CTkFrame(self.dashboard_page, fg_color="#1f1f1f", corner_radius=12)
        report_frame.pack(fill="both", expand=True, padx=12, pady=(12,6))

        header_row = ctk.CTkFrame(report_frame, fg_color="transparent")
        header_row.pack(fill="x", padx=8, pady=(6,4))
        ctk.CTkLabel(header_row, text="Full Attendance Report", font=("Segoe UI", 16, "bold"), text_color=TEXT_COLOR).pack(side="left")
        ctk.CTkButton(header_row, text="Export to Excel", width=140, fg_color=ACCENT_COLOR, command=self.export_displayed_report_to_excel).pack(side="right", padx=6)
        ctk.CTkButton(header_row, text="Refresh Counts", width=140, fg_color="#3A3A3A", command=self.update_registered_students).pack(side="right", padx=6)

        # This inner frame is where we dynamically place Text or Canvas
        self.report_display_frame = ctk.CTkFrame(report_frame, fg_color="#1f1f1f")
        self.report_display_frame.pack(fill="both", expand=True, padx=8, pady=6)

        # Initialize last displayed df
        self.last_displayed_df = pd.DataFrame()

    def create_register_page(self):
        self.register_page = ctk.CTkFrame(self.pages, fg_color="transparent")
        ctk.CTkLabel(self.register_page, text="Register Student", font=("Segoe UI", 22, "bold"),
                     text_color=PRIMARY_COLOR).pack(padx=12, pady=(12,6), anchor="w")
        body = ctk.CTkFrame(self.register_page, fg_color="transparent"); body.pack(fill="both", expand=True, padx=12, pady=8)
        left = ctk.CTkFrame(body, fg_color="#2C2C2C", corner_radius=12); left.pack(side="left", fill="both", expand=True, padx=(0,12), pady=6)
        self.preview_label = ctk.CTkLabel(left, text="Camera Preview", fg_color="transparent", text_color="#AAAAAA")
        self.preview_label.pack(expand=True, fill="both", padx=12, pady=12)
        right = ctk.CTkFrame(body, width=360, fg_color="#2C2C2C", corner_radius=12); right.pack(side="right", fill="y", padx=(12,0), pady=6)
        ctk.CTkLabel(right, text="Student Details", font=("Segoe UI", 16, "bold")).pack(pady=(12,8))
        self.entry_name = ctk.CTkEntry(right, placeholder_text="Full Name", width=320); self.entry_name.pack(pady=8)
        self.entry_roll = ctk.CTkEntry(right, placeholder_text="Roll Number", width=320); self.entry_roll.pack(pady=8)
        self.entry_email = ctk.CTkEntry(right, placeholder_text="Email Address", width=320); self.entry_email.pack(pady=8)
        self.register_btn = ctk.CTkButton(right, text="Start Camera", width=320, fg_color=ACCENT_COLOR, command=self.start_register_camera)
        self.register_btn.pack(pady=8)

    def create_attendance_page(self):
        self.attendance_page = ctk.CTkFrame(self.pages, fg_color="transparent")
        ctk.CTkLabel(self.attendance_page, text="Attendance Mode", font=("Segoe UI", 22, "bold"),
                     text_color=PRIMARY_COLOR).pack(padx=12, pady=(12,6), anchor="w")
        body = ctk.CTkFrame(self.attendance_page, fg_color="transparent"); body.pack(fill="both", expand=True, padx=12, pady=8)
        left = ctk.CTkFrame(body, fg_color="#2C2C2C", corner_radius=12); left.pack(side="left", fill="both", expand=True, padx=(0,12), pady=6)
        self.attendance_preview = ctk.CTkLabel(left, text="Camera Preview", fg_color="transparent", text_color="#AAAAAA")
        self.attendance_preview.pack(expand=True, fill="both", padx=12, pady=12)
        right = ctk.CTkFrame(body, width=360, fg_color="#2C2C2C", corner_radius=12); right.pack(side="right", fill="y", padx=(12,0), pady=6)
        self.attendance_btn = ctk.CTkButton(right, text="Start Attendance", width=320, fg_color=ACCENT_COLOR, command=self.start_attendance)
        self.attendance_btn.pack(pady=10)
        ctk.CTkButton(right, text="Stop Camera", width=320, fg_color="#3A3A3A", command=self._stop_camera).pack(pady=8)

    # ---------------- INITIALIZATION ----------------
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Attendance System")
        self.root.geometry("1100x700")

        # CAMERA STATE
        self.camera_running = False
        self.camera_mode = None
        self.cap = None
        self.camera_thread = None
        self.capture_btn = None

        # HEADER
        header = ctk.CTkFrame(root, height=80, corner_radius=0, fg_color=PRIMARY_COLOR)
        header.pack(fill="x")
        ctk.CTkLabel(header, text="✨ Smart Attendance System", font=("Segoe UI", 26, "bold"),
                     text_color=TEXT_COLOR).pack(padx=20, pady=18, anchor="w")

        # MAIN CONTAINER
        container = ctk.CTkFrame(root, fg_color="transparent")
        container.pack(fill="both", expand=True, padx=16, pady=12)

        # SIDEBAR
        sidebar = ctk.CTkFrame(container, width=230, corner_radius=12, fg_color="#2C2C2C")
        sidebar.pack(side="left", fill="y", padx=(0, 12))
        ctk.CTkLabel(sidebar, text="📌 MENU", font=("Segoe UI", 18, "bold"), text_color=ACCENT_COLOR).pack(pady=(18, 6))

        btn_style = dict(width=200, height=44, corner_radius=8, font=("Segoe UI", 14, "bold"),
                         fg_color=PRIMARY_COLOR, hover_color=ACCENT_COLOR)
        self.btn_dashboard = ctk.CTkButton(sidebar, text="🏠 Dashboard", command=lambda: self.show_page("dashboard"), **btn_style)
        self.btn_dashboard.pack(pady=8)
        self.btn_register = ctk.CTkButton(sidebar, text="👤 Register Student", command=lambda: self.show_page("register"), **btn_style)
        self.btn_register.pack(pady=8)
        self.btn_attendance = ctk.CTkButton(sidebar, text="🎬 Start Attendance", command=lambda: self.show_page("attendance"), **btn_style)
        self.btn_attendance.pack(pady=8)

        # REPORTS
        ctk.CTkLabel(sidebar, text="📊 REPORTS", font=("Segoe UI", 14, "bold"), text_color=TEXT_COLOR).pack(pady=(18, 6))
        ctk.CTkButton(sidebar, text="Full Report", command=self.generate_full_report, width=200, fg_color="#3A3A3A").pack(pady=6)
        ctk.CTkButton(sidebar, text="Today's Report", command=self.generate_today_report, width=200, fg_color="#3A3A3A").pack(pady=6)
        ctk.CTkButton(sidebar, text="Summary", command=self.generate_summary_report, width=200, fg_color="#3A3A3A").pack(pady=6)

        # VOICE
        ctk.CTkLabel(sidebar, text="🎤 VOICE", font=("Segoe UI", 14, "bold"), text_color=TEXT_COLOR).pack(pady=(18, 6))
        ctk.CTkButton(sidebar, text="Start Voice Command", command=self.start_voice_thread, width=200, fg_color=ACCENT_COLOR).pack(pady=6)

        # PAGES
        self.pages = ctk.CTkFrame(container, corner_radius=12)
        self.pages.pack(side="right", fill="both", expand=True)

        self.create_dashboard_page()
        self.create_register_page()
        self.create_attendance_page()
        self._init_log_panel()

        # initial DB-driven info
        self.update_registered_students()
        self.update_today_present_and_rate()

        self.show_page("dashboard")


if __name__ == "__main__":
    root = ctk.CTk()
    app = MainApp(root)
    root.mainloop()
