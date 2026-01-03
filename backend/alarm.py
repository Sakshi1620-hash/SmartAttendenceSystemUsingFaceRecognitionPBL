import pyttsx3

def speak_message(message):
    engine = pyttsx3.init()
    engine.setProperty('rate', 165)  # Speed (default ~200)
    engine.setProperty('volume', 1.0)  # Volume (0.0 to 1.0)
    
    # Optional: Change voice (0 = male, 1 = female, if available)
    voices = engine.getProperty('voices')
    engine.setProperty('voice', voices[1].id)  # Female voice (if available)
    
    engine.say(message)
    engine.runAndWait()
