#  Smart Attendance System Using Face Recognition

An **Smart Attendance System** that automates the process of marking student attendance using **facial recognition technology**.
The system captures student faces, identifies them in real time, and records attendance automatically with **voice feedback** and **speech command** support.

---

##  Features

*  **Face Registration** – Capture and store student faces securely.
*  **Automated Attendance** – Recognize registered faces and mark attendance automatically.
*  **Voice Feedback** – Provides audio responses using `pyttsx3`.
*  **Speech Commands** – Allows basic voice-based interaction using `SpeechRecognition`.
*  **Database Integration** – Stores face embeddings and student data in **MySQL**.
*  **CSV Report Generation** – Automatically generates attendance reports using `pandas`.
*  **Error Handling** – Detects duplicate faces, camera issues, and missing data.

---

##  Tech Stack

* **Language:** Python
* **Libraries:** OpenCV, face_recognition, numpy, pandas, pyttsx3, SpeechRecognition
* **Database:** MySQL 
* **Project Structure:**
  ```
  SmartAttendanceSystem/
  ├─ backend/          # Database and helper modules
  ├─ frontend/         # UI and main scripts
  ├─ faces/            # Captured student face images
  └─ reports/          # CSV attendance reports

* **IDE:** VS Code / PyCharm
* **Platform:** Localhost / XAMPP

---
##  Installation

1. Clone this repository:

   ```
   git clone https://github.com/SakshiRawat1620-hash/SmartAttendanceSystemUsingFaceRecognition.git
   ```
2. Navigate to the project directory:

   ```
   cd SmartAttendanceSystemUsingFaceRecognition
   ```
3. Install dependencies:

   ```
   pip install -r requirements.txt
   ```
4. Set up your MySQL database and update credentials in `backend/db_config.py`.
   
5. Run the project:

   ```
   python  -m frontend.main
   ```

---

##  How It Works

1. **Register Student:** The camera captures the student’s face and stores their encoding in the database.
2. **Recognize Faces:** During attendance, the system matches live faces with registered ones.
3. **Mark Attendance:** If recognized, attendance is recorded automatically in the database.
4. **Voice Feedback:** The system provides voice confirmation and generates a daily CSV report.

---